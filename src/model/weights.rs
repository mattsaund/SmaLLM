//! Binds the tensors of a model file to the roles the forward pass uses.
//!
//! Weight matrices are never copied. A [`Matrix`] records where a tensor
//! sits in the file mapping, and the kernels read it from there. Only the
//! small vectors, norm weights, biases and convolution kernels, are expanded
//! to f32.
//!
//! Binding checks every shape against the configuration, so the forward
//! pass can index without further checks.

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::{Fold, Gguf, Mapping, TensorInfo};
use crate::kernels;
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;

use super::blocks::{CompressWeights, IndexerWeights};
use super::config::{
    Beside, Config, Decay, DeltaKind, DeltaNet, Indexer, LayerSpec, Mixer, Passes, Routing, Rwkv,
    Scored, Ssm, Switch,
};
use super::cross::CrossStack;
use super::decide::DecisionHead;
use super::draft::{self, DraftWeights};
use super::engram::EngramWeights;
use super::forward::decays;
use super::head_norm::HeadNorm;
use super::hyper::HyperWeights;
use super::inkling::InklingWeights;
use super::metis::{self, MetisWeights};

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
    /// The factors of its rows, for weights in 8-bit floats.
    pub scales: Option<RowScales>,
    /// How its rows are folded, for weights that are stored so.
    pub fold: Option<Fold>,
}

/// Factors of a matrix's rows. 8-bit floats need them, since they reach from
/// 1/512 to 448 whatever the weights are. A file has one for the matrix, one
/// for each row, or one for each of the matrices stacked in it.
#[derive(Clone, Copy, Debug)]
pub struct RowScales {
    /// Byte offset of the first from the start of the file.
    offset: usize,
    count: NonZeroU32,
}

impl RowScales {
    /// The factors that `file` has for the matrix `name` of type `ty`, whose
    /// `rows` are those of `stacked` matrices. They are in `{name}.scale`,
    /// without the `.weight`.
    fn bind(
        file: &Gguf,
        (name, ty): (&str, TensorType),
        rows: usize,
        stacked: usize,
    ) -> Result<Option<RowScales>> {
        let name = format!("{}.scale", name.strip_suffix(".weight").unwrap_or(name));
        if ty != TensorType::F8E4M3 || file.tensor(&name).is_none() {
            return Ok(None);
        }
        let (tensor, ty) = supported(file, &name)?;
        let count = tensor.n_elements();
        let fits = ty == TensorType::F32 && [1, stacked, rows].contains(&count);
        match u32::try_from(count).map(NonZeroU32::new) {
            Ok(Some(count)) if fits => Ok(Some(RowScales {
                offset: tensor.offset,
                count,
            })),
            _ => Err(Error::format(format!(
                "tensor {name} has {count} numbers, expected 1 or {rows} in 32-bit floats"
            ))),
        }
    }
}

/// The tensor `{name}.scale`, with factors for what the matrix
/// `{name}.weight` puts out. The factors of 8-bit floats are not among
/// these, since their [`Matrix`] has them.
pub(super) fn outer_scale<'a>(file: &'a Gguf, name: &str) -> Option<&'a TensorInfo> {
    let weights = file.tensor(&format!("{name}.weight"));
    match weights.and_then(|tensor| tensor.ty) {
        Some(TensorType::F8E4M3) => None,
        _ => file.tensor(&format!("{name}.scale")),
    }
}

impl Matrix {
    /// What row `row` is multiplied by.
    pub(crate) fn scale(&self, map: &Mapping, row: usize) -> f32 {
        let Some(scales) = self.scales else {
            return 1.0;
        };
        let count = scales.count.get() as usize;
        let start = scales.offset + row * count / self.rows * 4;
        let bytes = &map.as_slice()[start..start + 4];
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// Where row `row` is in the file.
    pub(crate) fn place(&self, row: usize) -> Range<usize> {
        let start = self.offset + row * self.row_bytes;
        start..start + self.row_bytes
    }

    /// Reads row `row` as 32-bit floats.
    pub(crate) fn read(&self, map: &Mapping, row: usize, out: &mut [f32]) {
        dequantize_row(self.ty, &map.as_slice()[self.place(row)], out);
        if self.scales.is_some() {
            let scale = self.scale(map, row);
            out.iter_mut().for_each(|value| *value *= scale);
        }
        if let Some(fold) = self.fold {
            fold.undo(kernels::best(), map, out);
        }
    }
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

impl Linear {
    /// The map that `rows` of this one's rows make, from its row `first` on.
    pub(crate) fn part(&self, first: usize, rows: usize) -> Linear {
        let bias = self.bias.as_ref();
        Linear {
            matrix: self.matrix,
            first_row: self.first_row + first,
            rows,
            bias: bias.map(|bias| bias[first..first + rows].to_vec()),
        }
    }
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
    /// Normalization of queries and keys, when the model has it.
    pub q_norm: Option<HeadNorm>,
    pub k_norm: Option<HeadNorm>,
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
    /// What makes the values more than a projection of the block's input.
    pub values: Option<Box<Values>>,
    /// How much of its part along the token's own value each head's output
    /// loses (Limite).
    pub own_value: Option<Vec<f32>>,
    pub out: Linear,
    /// The indexer of a layer that chooses what it attends to.
    pub indexer: Option<Box<IndexerWeights>>,
    /// The adapters of the queries, keys, values and output, when they are
    /// part of the model.
    pub switched: Option<Box<[SwitchedMap; 4]>>,
}

/// The adapters of one weight matrix in a model that has them built in
/// (Granite Switch): the two narrow matrices of each, one adapter's after
/// another's. The first is no adapter, only a place for it.
pub struct SwitchedMap {
    pub a: ExpertMatrix,
    pub b: ExpertMatrix,
}

impl SwitchedMap {
    /// Binds the adapters of `name`, a matrix of `rows` by `cols`.
    fn bind(
        file: &Gguf,
        name: &str,
        switch: &Switch,
        rows: usize,
        cols: usize,
    ) -> Result<SwitchedMap> {
        let narrow = |part: &str, rows: usize, cols: usize| -> Result<ExpertMatrix> {
            let name = format!("{name}.{part}");
            Ok(ExpertMatrix {
                matrix: stacked(file, &name, switch.adapters + 1, rows, cols)?,
                rows,
                stride: rows,
                offset: 0,
            })
        };
        Ok(SwitchedMap {
            a: narrow("lora_a", switch.rank, cols)?,
            b: narrow("lora_b", rows, switch.rank)?,
        })
    }
}

/// What makes the values of an attention block more than a projection of
/// its input. See `forward/values.rs`.
pub enum Values {
    /// The projection reads a blend of the token's embedding and the block's
    /// input, with this much of the input (Ricursive).
    Residual(f32),
    /// An embedding of the token joins them, through a gate per head
    /// (Limite).
    Embedded(Linear),
    /// Experts chosen for each token make them (K2 Horizon).
    Experts(ValueExperts),
    /// The values of the first block, which later ones take parts of (Quark).
    First,
    /// Those of a later one.
    AfterFirst(FirstValues),
}

/// How the values of the first block join those of a later one. What a block
/// reads makes a gate for each of its value heads, and how much each head of
/// the first block adds to it.
pub struct FirstValues {
    /// The map that makes both: first the gates, then a row of parts for each
    /// head.
    pub parts: Linear,
    /// What is added to the parts, whatever the block reads.
    pub always: Vec<f32>,
    /// Value heads of the first block.
    pub heads: usize,
}

/// What runs beside the attention of a block, see [`Beside`].
pub enum BesideWeights {
    Mamba(Box<MambaWeights>),
    /// The convolution, and the share of attention's output in each channel.
    ShortConv(Box<(ConvWeights, Vec<f32>)>),
}

/// Value projections, of which a router picks a few for each token.
pub struct ValueExperts {
    pub routing: Routing,
    pub router: Linear,
    /// Added to the scores when experts are chosen, but not when their
    /// outputs are weighed.
    pub choice_bias: Option<Vec<f32>>,
    pub experts: ExpertMatrix,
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
/// carries B and C of every group, after the channels. In PLaMo 2 the rows of
/// the gate and of the signal take turns, head by head, so both maps are the
/// whole matrix.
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
    /// The epsilon of that norm, when it is not the model's (Metis 16).
    pub norm_eps: Option<f32>,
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

/// The weights of a delta net.
pub struct DeltaWeights {
    /// Queries, keys and values: one map that yields them side by side, or
    /// one for each, in that order.
    pub inputs: Vec<DeltaInput>,
    /// The output gate.
    pub z: Factored,
    /// Each head's correction and decay.
    pub gates: DeltaGates,
    /// Added to what the decays are made of.
    pub alpha_bias: Vec<f32>,
    /// How much further a token opens the gate it writes to a head by than
    /// the one it erases by, before their sigmoids. `None` where it is one
    /// gate (not in Raon 1).
    pub write: Option<Linear>,
    /// Each head's decay rate (see [`Decay`]).
    pub rates: Vec<f32>,
    /// Zeros, the bias that the convolutions do not have.
    pub conv_bias: Vec<f32>,
    /// The gain of the norm that each head's output gets.
    pub norm: Vec<f32>,
    pub out: Linear,
}

/// The weights of lightning attention.
pub struct LightningWeights {
    /// Each head's query, key and value, head by head.
    pub qkv: Linear,
    /// The output gate.
    pub gate: Linear,
    /// The gains of the norm of all heads' outputs.
    pub norm: Vec<f32>,
    pub out: Linear,
    /// What each head keeps of its state from one token to the next.
    pub decays: Vec<f32>,
}

/// A part of a delta net's queries, keys and values, or all of them.
pub struct DeltaInput {
    pub map: Linear,
    /// The convolution kernel of its outputs, tap by tap: `conv[tap *
    /// channels + channel]`.
    pub conv: Vec<f32>,
}

/// A linear map, or the product of two: down to a low rank, and back up.
pub struct Factored {
    pub down: Option<Linear>,
    pub up: Linear,
}

/// How a delta net's file stores what its heads' corrections (betas) and
/// decays (alphas) are made of. A layer has one, so its size does not matter.
#[allow(clippy::large_enum_variant)]
pub enum DeltaGates {
    /// Betas and alphas of all heads.
    Apart(Linear, Factored),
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
    /// Weight and bias of the norm of each head's output. `None` in the
    /// distillations of Qwen that have none.
    pub head_norm: Option<(Vec<f32>, Vec<f32>)>,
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
    /// The bonus each head gives the current token, per key channel. `None`
    /// in the distillations of Qwen, which read the state after the update.
    pub first: Option<Vec<f32>>,
}

/// The parts of RWKV-7's time mixing. Its low-rank maps each take an input
/// of their own: `{name}0 + {name}2 * f({name}1 * x)`.
pub struct TimeMix7 {
    /// How far each input moves toward the previous token: receptance,
    /// decay, key, value, in-context learning rate, then gate if there is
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
    /// The gate on the output, when there is one.
    pub gate: Option<(Linear, Linear)>,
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
/// [`Mla`](super::config::Mla) for the shape.
pub struct MlaWeights {
    /// The compression of the hidden state that queries are made from, and
    /// its norm. `None` when `q` reads the hidden state itself.
    pub q_a: Option<(Linear, Vec<f32>)>,
    /// Every head's query: the part that meets the latent, then the part
    /// that meets the shared key.
    pub q: Linear,
    /// The latent, then the key that all heads share, and the norm of the
    /// latent. `None` in a layer that reads another layer's cache.
    pub kv_a: Option<(Linear, Vec<f32>)>,
    /// Normalization of the shared key, before it rotates (dots.note).
    pub k_norm: Option<Vec<f32>>,
    /// Factors on the heads' queries that grow with the position (Mistral
    /// Large 4).
    pub growth: Option<Growth>,
    pub absorb: Absorb,
    /// The value half of each head's up-projection: from the latent the
    /// head attended to, to its value.
    pub values: HeadMatrix,
    /// Gates on the values, when the model has them: one per head or one per
    /// element, which is scaled by the sigmoid of its gate (Ling 3, Hy 4).
    pub gate: Option<Linear>,
    /// One learned score per head that joins every softmax, as in
    /// [`AttentionWeights::sinks`] (Hy 4).
    pub sinks: Option<Vec<f32>>,
    /// The indexer of a layer that chooses what it attends to.
    pub indexer: Option<Box<IndexerWeights>>,
    pub out: Linear,
}

/// The weights of compressed convolutional attention (ZAYA1). See
/// `forward/cca.rs`.
pub struct CcaWeights {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    /// The first convolution: two taps per channel, the earlier one first.
    pub conv: Vec<f32>,
    pub conv_bias: Vec<f32>,
    /// The second one: a square matrix per head for the position before,
    /// then one per head for the position itself.
    pub groups: Matrix,
    pub groups_bias: Vec<f32>,
    /// What the keys of each head are multiplied by.
    pub temperature: Vec<f32>,
    pub out: Linear,
}

/// Factors on the queries of each head, `scale * ln(position + 1) + offset`,
/// which keep attention sharp over long contexts (Mistral Large 4).
pub struct Growth {
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
}

impl Growth {
    /// The factors at `position`, one per head.
    pub fn at(&self, position: usize) -> impl Iterator<Item = f32> {
        let log = (position as f64).ln_1p() as f32;
        let heads = self.scale.iter().zip(&self.offset);
        heads.map(move |(scale, offset)| scale * log + offset)
    }
}

/// What a block mixes positions with.
pub enum MixerWeights {
    Attention(AttentionWeights),
    /// A linear map in the place of attention (DeciLM).
    Linear(Linear),
    ShortConv(ConvWeights),
    Mla(MlaWeights),
    /// DeepSeek V4's attention, see `forward/compress.rs`.
    Compress(Box<CompressWeights>),
    Cca(Box<CcaWeights>),
    Mamba(Box<MambaWeights>),
    Delta(Box<DeltaWeights>),
    Lightning(Box<LightningWeights>),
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
    /// What the down projection reads is divided by these (MPT files that
    /// were quantized with AWQ).
    pub divisors: Option<Vec<f32>>,
    /// The adapters of the gate, up and down projections, when they are part
    /// of the model.
    pub switched: Option<Box<[SwitchedMap; 3]>>,
}

impl Dense {
    /// A network of these maps and nothing beside them.
    pub fn plain(gate: Option<Linear>, up: Linear, down: Linear) -> Dense {
        Dense {
            gate,
            up,
            down,
            sub_norm: None,
            divisors: None,
            switched: None,
        }
    }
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

/// A table of the experts that each token of the vocabulary goes through. It
/// stays in the file, as 32-bit integers.
pub struct ExpertTable {
    /// Byte offset from the start of the file, and experts per token.
    offset: usize,
    used: usize,
}

impl ExpertTable {
    /// The number that GGUF files have for 32-bit integers.
    const I32: u32 = 26;

    /// Binds the table of layer `layer`, with `used` of `count` experts for
    /// every token, and checks that it names experts that there are.
    fn bind(
        file: &Gguf,
        layer: usize,
        (used, count): (usize, usize),
        n_vocab: usize,
    ) -> Result<ExpertTable> {
        let name = format!("blk.{layer}.ffn_gate_tid2eid.weight");
        let bad = |what: &str| Error::format(format!("tensor {name}: {what}"));
        let tensor = file.tensor(&name).ok_or_else(|| bad("missing"))?;
        if tensor.type_id != ExpertTable::I32 || tensor.shape() != Some([used, n_vocab]) {
            return Err(bad("not a table of experts for every token"));
        }
        // The file reader knows the size of weights only.
        let bytes = (used * n_vocab).checked_mul(size_of::<i32>());
        let end = bytes.and_then(|bytes| tensor.offset.checked_add(bytes));
        let table = end.and_then(|end| file.mapping().as_slice().get(tensor.offset..end));
        let table = table.ok_or_else(|| bad("extends past the end of the file"))?;
        let mut experts = table.chunks_exact(size_of::<i32>());
        let known = |raw: &[u8]| {
            let expert = i32::from_le_bytes(raw.try_into().expect("four bytes"));
            usize::try_from(expert).is_ok_and(|expert| expert < count)
        };
        if !experts.all(known) {
            return Err(bad("names an expert that is not there"));
        }
        Ok(ExpertTable {
            offset: tensor.offset,
            used,
        })
    }

    /// How many experts it names for a token.
    pub fn used(&self) -> usize {
        self.used
    }

    /// The experts of `token`.
    pub fn of<'m>(&self, map: &'m Mapping, token: u32) -> impl Iterator<Item = u32> + use<'m> {
        let bytes = self.used * size_of::<i32>();
        let start = self.offset + token as usize * bytes;
        let experts = map.as_slice()[start..start + bytes].chunks_exact(size_of::<i32>());
        experts.map(|raw| u32::from_le_bytes(raw.try_into().expect("four bytes")))
    }
}

/// The rest of a router that makes a vector of each token and scores the
/// experts through a small network of it (ZAYA1). See `forward/depth.rs`.
pub struct DepthRouter {
    /// How much of the vector of the block before joins. `None` in the first
    /// block.
    pub mix: Option<Vec<f32>>,
    /// The gains of the norm of what the network reads.
    pub norm: Vec<f32>,
    pub first: Linear,
    pub second: Linear,
    /// One score per expert, and one for none of them.
    pub out: Linear,
    /// Added to the scores when an expert is chosen, but not when its output
    /// is weighed.
    pub bias: Vec<f32>,
}

impl DepthRouter {
    /// Binds the router of layer `index`, which has `count` experts, when it
    /// is one of these.
    fn bind(file: &Gguf, index: usize, count: usize) -> Result<Option<DepthRouter>> {
        let name = |part: &str| format!("blk.{index}.{part}");
        if file.tensor(&name("ffn_router_norm.weight")).is_none() {
            return Ok(None);
        }
        // The vectors are as wide in every block, or they could not join.
        let first = file.tensor("blk.0.ffn_router_norm.weight");
        let width = first.map_or(0, TensorInfo::n_elements);
        Ok(Some(DepthRouter {
            mix: match index {
                0 => None,
                _ => Some(vector(file, &name("ffn_router_eda.weight"), width)?),
            },
            norm: vector(file, &name("ffn_router_norm.weight"), width)?,
            first: whole(file, &name("ffn_router_fc1"), width, width)?,
            second: whole(file, &name("ffn_router_fc2"), width, width)?,
            out: whole(file, &name("ffn_router_out"), count + 1, width)?,
            bias: vector(file, &name("exp_probs_b.bias"), count + 1)?,
        }))
    }
}

/// A mixture of experts: each token goes through a few of many small
/// feed-forward networks, chosen by a router.
pub struct Experts {
    /// Scores every expert for a token.
    pub router: Linear,
    /// The rest of the router, when that has more to it. The scores come
    /// from there, and `router` makes what it reads.
    pub depth: Option<Box<DepthRouter>>,
    /// Added to the scores when experts are chosen, but not when their
    /// outputs are weighed (LFM2 MoE).
    pub choice_bias: Option<Vec<f32>>,
    /// The bias that takes the place of `choice_bias` for rows of media
    /// (DeepSeek V4's and V4.1's images). Such rows choose by the scores in
    /// layers with `by_token` as well.
    pub media_bias: Option<Vec<f32>>,
    /// The experts of each token of the vocabulary, for layers that do not
    /// choose them by the scores (DeepSeek V4).
    pub by_token: Option<ExpertTable>,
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
    /// The space the experts work in, when it is not the hidden state's.
    pub latent: Option<Latent>,
    /// The norm of what each expert puts out, before the router's weights
    /// apply.
    pub post_norm: Option<ExpertNorm>,
    /// The gains of the RMS norm of what the shared expert puts out (Ergo).
    pub shared_norm: Option<Vec<f32>>,
    /// The second mixture of GroveMoE, whose router is the first one's.
    pub chunks: Option<Box<Experts>>,
}

/// An RMS norm of what experts put out.
pub enum ExpertNorm {
    /// Gains that all experts have in common. They multiply what is
    /// normalized then (Muse Spark).
    Shared(Vec<f32>),
    /// A row of gains for each expert, which multiply what is normalized
    /// already (Ergo). They stay in the file until a row is used.
    Each(Matrix),
}

impl Experts {
    /// Experts with nothing beside the usual.
    pub fn plain(
        router: Linear,
        gate: Option<ExpertMatrix>,
        up: ExpertMatrix,
        down: ExpertMatrix,
    ) -> Experts {
        Experts {
            router,
            depth: None,
            choice_bias: None,
            media_bias: None,
            by_token: None,
            gate,
            up,
            down,
            biases: None,
            scales: [None, None, None],
            shared: None,
            latent: None,
            post_norm: None,
            shared_norm: None,
            chunks: None,
        }
    }

    /// Whether what goes into their space is the hidden state as it was before
    /// the block.
    pub fn enters_early(&self) -> bool {
        let latent = self.latent.as_ref();
        latent.is_some_and(|latent| latent.early_norm.is_some())
    }

    /// Number of experts.
    pub fn count(&self) -> usize {
        self.up.matrix.rows / self.up.stride
    }

    /// Width of what an expert reads and puts out.
    pub fn width(&self) -> usize {
        self.up.matrix.cols
    }

    /// Width of the space the experts work in, zero when it is the hidden
    /// state's.
    pub fn latent_width(&self) -> usize {
        self.latent.as_ref().map_or(0, |latent| latent.down.rows)
    }

    /// Whether these are `count` experts that work on the hidden state, and
    /// that a router alone picks.
    pub fn usual(&self, count: usize) -> bool {
        self.count() == count && self.latent.is_none() && self.depth.is_none()
    }

    /// The widest of the experts and the chunk experts inside.
    fn widest(&self) -> usize {
        let chunks = self.chunks.as_ref().map_or(0, |chunks| chunks.up.rows);
        self.up.rows.max(chunks)
    }
}

/// A smaller space that the experts of a layer work in (Nemotron 3 Super,
/// Hy 4 Flash). The router and a shared expert stay outside of it.
pub struct Latent {
    /// Into the space.
    pub down: Linear,
    /// Out of it.
    pub up: Linear,
    /// The gains of an RMS norm of what the experts read (Muse Spark).
    pub norm: Option<Vec<f32>>,
    /// The gains of an RMS norm of what goes into the space, and what the
    /// router reads, where that is the hidden state as it was before the block
    /// (NemoChonk).
    pub early_norm: Option<Vec<f32>>,
    /// The gains of an RMS norm of the sum of what they put out (Kimi K3, Hy
    /// 4 Flash).
    pub sum_norm: Option<Vec<f32>>,
}

/// How the halves of a block join the hidden state, where they are not
/// simply added to it.
pub struct Joins {
    pub attn: Join,
    pub ffn: Join,
}

/// The hidden state becomes `stream * x + shift + branch * output`.
pub struct Join {
    pub stream: Factor,
    /// One value for each channel. Empty for none.
    pub shift: Vec<f32>,
    pub branch: Factor,
}

/// A multiplier for all channels, or one for each.
pub enum Factor {
    One(f32),
    Each(Vec<f32>),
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

/// The small network that weighs what a block taps (Limite). See
/// `forward/taps.rs`.
pub struct Taps {
    pub down: Linear,
    /// Two weights per tap: those of what attention reads, then those of
    /// what its output joins.
    pub up: Linear,
}

/// The weights of one block.
pub struct Layer {
    /// The norm of what the mixer reads. `None` in models that normalize
    /// only what it puts out.
    pub attn_norm: Option<Norm>,
    pub mixer: MixerWeights,
    /// A Mamba block that reads what the mixer reads and adds to what it
    /// puts out (Falcon-H1).
    pub beside: Option<BesideWeights>,
    /// Normalization of the mixer's output, when the model has it.
    pub attn_post_norm: Option<Vec<f32>>,
    /// The norm of what the feed-forward network reads. `None` when it reads
    /// what attention reads, or the hidden state as it is.
    pub ffn_norm: Option<Norm>,
    pub ffn: FeedForward,
    /// Normalization of the feed-forward output, when the model has it.
    pub ffn_post_norm: Option<Vec<f32>>,
    /// Experts that read the block's input behind a norm of their own and
    /// add to its output (Arctic).
    pub experts_beside: Option<Box<(Norm, Experts)>>,
    /// How the halves join the hidden state. `None` where both are simply
    /// added.
    pub joins: Option<Box<Joins>>,
    /// How the block mixes the inputs of earlier ones, when it does.
    pub taps: Option<Box<Taps>>,
    pub per_layer: Option<PerLayerWeights>,
    /// A multiplier on the block's output, when the model has one. With
    /// `Config::embedding_skips` it is on the embeddings that join it.
    pub output_scale: Option<f32>,
    /// The maps the block reads rows of an image with, in a model with
    /// visual experts (CogVLM).
    pub visual: Option<Box<Visual>>,
}

/// The visual experts of a block of CogVLM: the attention's maps and the
/// network the rows of an image go through in place of the block's own.
/// The norms are the block's.
pub struct Visual {
    pub attention: AttentionWeights,
    pub ffn: Dense,
}

impl Visual {
    /// The experts of the block named by `name`, where the file has them:
    /// fused maps of queries, keys and values (`vis_attn_qkv`), the output
    /// (`vis_attn_output`) and a gated network (`vis_gate`, `vis_up` and
    /// `vis_down`). Only CogVLM2's fused map has a bias.
    fn bind(
        file: &Gguf,
        name: &dyn Fn(&str) -> String,
        spec: &LayerSpec,
        d: usize,
    ) -> Result<Option<Box<Visual>>> {
        if file.tensor(&name("vis_attn_qkv.weight")).is_none() {
            return Ok(None);
        }
        let (q_dim, kv_dim, v_dim) = (spec.q_dim(), spec.kv_dim(), spec.v_dim());
        let rows = q_dim + kv_dim + v_dim;
        let fused = matrix(file, &name("vis_attn_qkv.weight"), rows, d)?;
        let bias = optional_vector(file, &name("vis_attn_qkv.bias"), rows)?;
        let part = |first_row: usize, rows: usize| Linear {
            matrix: fused,
            first_row,
            rows,
            bias: bias
                .as_ref()
                .map(|b| b[first_row..first_row + rows].to_vec()),
        };
        let attention = AttentionWeights {
            q: part(0, q_dim),
            kv: Some((part(q_dim, kv_dim), Some(part(q_dim + kv_dim, v_dim)))),
            q_norm: None,
            k_norm: None,
            gate: None,
            sub_norm: None,
            sinks: None,
            values: None,
            own_value: None,
            out: whole(file, &name("vis_attn_output"), d, spec.out_dim())?,
            indexer: None,
            switched: None,
        };
        let n_ff = spec.n_ff;
        let ffn = Dense::plain(
            Some(whole(file, &name("vis_gate"), n_ff, d)?),
            whole(file, &name("vis_up"), n_ff, d)?,
            whole(file, &name("vis_down"), d, n_ff)?,
        );
        Ok(Some(Box::new(Visual { attention, ffn })))
    }
}

impl Layer {
    /// The block's mixture of experts, when it has one.
    pub fn experts(&self) -> Option<&Experts> {
        match (&self.ffn, &self.experts_beside) {
            (FeedForward::Experts(experts), _) => Some(experts),
            (_, Some(beside)) => Some(&beside.1),
            _ => None,
        }
    }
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
#[derive(Default)]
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
    fn bind(file: &Gguf, config: &Config) -> Result<Head> {
        // The head of a decision model can have the same names, and is bound
        // in `decide.rs`.
        if config.decision.is_some() {
            return Ok(Head::default());
        }
        let d = config.n_embd;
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
        let output = match config.output_embeds {
            true => Some(
                next("output")?.ok_or_else(|| Error::format("missing tensor: output.weight"))?,
            ),
            false => None,
        };
        let dense = [output, next("dense_2")?, next("dense_3")?];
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
    /// One row per token: every layer's slice side by side. EmbeddingGemma 2
    /// has none.
    pub token_embd: Option<Matrix>,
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
    /// The layers in the order they run. One that runs several times is in
    /// several places.
    pub layers: Vec<Arc<Layer>>,
    pub per_layer_inputs: Option<PerLayerInputs>,
    /// The residual streams of Gemma 3n.
    pub altup: Option<Altup>,
    /// Weight and bias of a layer norm of the token embeddings (RWKV).
    pub embd_norm: Option<(Vec<f32>, Vec<f32>)>,
    /// Everything else of an Inkling model, whose blocks are bound by
    /// `inkling.rs`. `layers` is empty then.
    pub inkling: Option<InklingWeights>,
    pub extras: Extras,
}

/// What only a few models have beside their blocks. Empty for the others.
#[derive(Default)]
pub struct Extras {
    /// Where the low stack's state starts at every token (HRM-Text).
    pub low_state: Vec<f32>,
    /// What joins the values, one row per token of the vocabulary (Limite).
    pub value_embd: Option<Matrix>,
    /// What embeddings are shifted by, and then scaled by (ZAYA1).
    pub embd_scale: Option<(Vec<f32>, Vec<f32>)>,
    /// The blocks of a Metis model, which `metis.rs` binds. `layers` is empty
    /// then.
    pub metis: Option<Box<MetisWeights>>,
    /// Hyper-connections between the residual streams of a model.
    pub hyper: Option<HyperWeights>,
    /// The table that some models look n-grams up in.
    pub engram: Option<EngramWeights>,
    /// What weighs the streams that blocks read (Kimi K3).
    pub residuals: Option<ResidualQueries>,
    /// What a decoder attends to an encoder's rows with, and T5's encoder.
    /// `layers` are the decoder's.
    pub cross: Option<CrossStack>,
    /// The head of a decision model.
    pub decision: Option<DecisionHead>,
    /// What a draft model has beside its blocks.
    pub draft: Option<Box<DraftWeights>>,
}

/// The vectors that residual streams are scored by (`forward/residuals.rs`).
pub struct ResidualQueries {
    /// For each block what its attention reads, and then its network.
    pub layers: Vec<[Vec<f32>; 2]>,
    /// What the output reads.
    pub output: Vec<f32>,
}

impl ResidualQueries {
    fn bind(file: &Gguf, config: &Config) -> Result<ResidualQueries> {
        let d = config.n_embd;
        let layer = |index: usize| -> Result<[Vec<f32>; 2]> {
            let query =
                |half: &str| vector(file, &format!("blk.{index}.{half}_res_score.weight"), d);
            Ok([query("attn")?, query("ffn")?])
        };
        Ok(ResidualQueries {
            layers: (0..config.n_layer).map(layer).collect::<Result<_>>()?,
            output: vector(file, "output_res_score.weight", d)?,
        })
    }
}

impl Extras {
    fn bind(
        file: &Gguf,
        config: &Config,
        layers: &[Arc<Layer>],
        token_embd: Matrix,
    ) -> Result<Extras> {
        let d = config.n_embd;
        let embeds = |layer: &Arc<Layer>| match &layer.mixer {
            MixerWeights::Attention(weights) => {
                matches!(weights.values.as_deref(), Some(Values::Embedded(_)))
            }
            _ => false,
        };
        Ok(Extras {
            low_state: match config.passes {
                Some(Passes::Hierarchy { .. }) => vector(file, "hrm.z_l_init", d)?,
                _ => Vec::new(),
            },
            value_embd: match layers.iter().any(embeds) {
                true => {
                    // Every layer has values of the same width.
                    let width = config.max_kv_dim();
                    if config.layers.iter().any(|layer| layer.kv_dim() != width) {
                        return Err(Error::unsupported("value embeddings of several widths"));
                    }
                    Some(matrix(file, "value_embd.weight", config.n_vocab, width)?)
                }
                false => None,
            },
            embd_scale: match file.tensor("res_scale_in.weight") {
                Some(_) => Some((
                    vector(file, "res_scale_in.bias", d)?,
                    vector(file, "res_scale_in.weight", d)?,
                )),
                None => None,
            },
            metis: None,
            hyper: match &config.hyper {
                Some(hyper) => Some(HyperWeights::bind(file, config, hyper)?),
                None => None,
            },
            engram: match &config.engram {
                Some(engram) => Some(EngramWeights::bind(file, config, engram)?),
                None => None,
            },
            residuals: match config.residual_group {
                0 => None,
                _ => Some(ResidualQueries::bind(file, config)?),
            },
            cross: match config.cross {
                Some(_) => Some(CrossStack::bind(file, config, token_embd)?),
                None => None,
            },
            decision: match &config.decision {
                Some(decision) => DecisionHead::bind(file, config, decision)?,
                None => None,
            },
            draft: match &config.draft {
                Some(draft) => Some(Box::new(DraftWeights::bind(file, config, draft)?)),
                None => None,
            },
        })
    }
}

impl Weights {
    /// Whether any layer's experts read the hidden state as it was before the
    /// block, through a norm of their own.
    pub fn enter_early(&self) -> bool {
        let mut layers = self.layers.iter();
        layers.any(|layer| layer.experts().is_some_and(Experts::enters_early))
    }

    /// Binds every tensor the configuration calls for. Fills in each
    /// layer's `n_ff` when the metadata left it out.
    pub fn bind(file: &Gguf, config: &mut Config) -> Result<Weights> {
        let d = config.n_embd;

        // Inkling pads its embedding and output matrices past the
        // vocabulary. Only the rows of real tokens are read.
        let vocab_rows = config
            .inkling
            .map_or(config.n_vocab, |inkling| inkling.n_vocab_padded);
        let (token_embd, output) = match &config.draft {
            Some(draft) => draft::ends(file, config, draft)?,
            None => ends(file, config, vocab_rows)?,
        };
        // LFM2 files name the final norm after the embeddings, NeoBERT's
        // after the encoder and T5's after the decoder.
        let output_norm = match file.tensor("output_norm.weight") {
            None if config.cross.is_some() => norm(file, "dec.output_norm", d)?,
            None if file.tensor("enc.output_norm.weight").is_some() => {
                norm(file, "enc.output_norm", d)?
            }
            None if config.learned_gains && !config.normed_streams() => {
                norm(file, "token_embd_norm", d)?
            }
            None => Norm::default(),
            Some(_) => norm(file, "output_norm", d)?,
        };
        let positions = match config.learned_positions {
            true => Some(matrix(file, "position_embd.weight", config.n_ctx_train, d)?),
            false => None,
        };
        let head = Head::bind(file, config)?;
        if config.inkling.is_some() || config.metis.is_some() {
            let inkling = match config.inkling {
                Some(_) => Some(super::inkling::bind(file, config)?),
                None => None,
            };
            let metis = match config.metis {
                Some(_) => Some(Box::new(metis::bind(file, config)?)),
                None => None,
            };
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
                inkling,
                extras: Extras {
                    metis,
                    ..Extras::default()
                },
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
                divisors(file, "rope_freqs.weight", first.rope_dims / 2)?
            }
            _ => None,
        };
        // LongRoPE (Phi-3) stores short and long divisors under other names.
        let rotated = config
            .layers
            .iter()
            .filter(|layer| layer.mixer == Mixer::Attention && layer.rope_factors)
            .map(|layer| layer.rope_dims / 2)
            .max()
            .unwrap_or(0);
        let rope_factors = match rope_factors {
            Some(factors) => Some(factors),
            None => divisors(file, "rope_factors_short.weight", rotated)?,
        };
        let rope_factors_long = divisors(file, "rope_factors_long.weight", rotated)?;

        let per_layer = config.per_layer_embd;
        let per_layer_inputs = if per_layer > 0 {
            let width = per_layer.saturating_mul(config.n_layer);
            let name = "per_layer_token_embd.weight";
            Some(PerLayerInputs {
                token_embd: match config.output_embeds {
                    true => None,
                    false => Some(matrix(file, name, config.n_vocab, width)?),
                },
                model_proj: whole(file, "per_layer_model_proj", width, d)?,
                proj_norm: vector(file, "per_layer_proj_norm.weight", per_layer)?,
            })
        } else {
            None
        };
        // RWKV normalizes the embeddings, and so do ModernBERT and Quark.
        let channel_mixing = config.rwkv.is_some_and(|rwkv| !rwkv.qwen);
        let embd_norm = if channel_mixing || config.embedding_norm {
            let bias = optional_vector(file, "token_embd_norm.bias", d)?;
            Some((
                vector(file, "token_embd_norm.weight", d)?,
                bias.unwrap_or_else(|| vec![0.0; d]),
            ))
        } else {
            None
        };

        let prefix = config.block_prefix;
        let mut layers: Vec<Arc<Layer>> = Vec::with_capacity(config.n_layer);
        let blocks: Vec<usize> = (0..config.n_layer).map(|i| config.block_of(i)).collect();
        // Feed-forward widths, which come from the tensors.
        let mut widths: Vec<(usize, usize)> = Vec::with_capacity(config.n_layer);
        let normed = config.pre_norms || config.normed_streams();
        let first_heads = config.layers.first().map_or(0, |layer| layer.n_head_kv);
        for (layer, spec) in config.layers.iter_mut().enumerate() {
            let index = blocks[layer];
            // A block that runs again has the weights of its first run.
            if config.passes.is_some() {
                if let Some(first) = blocks[..layer].iter().position(|&other| other == index) {
                    layers.push(Arc::clone(&layers[first]));
                    (spec.n_ff, spec.n_ff_expert) = widths[first];
                    widths.push(widths[first]);
                    continue;
                }
            }
            let name = |part: &str| format!("{prefix}.{index}.{part}");
            let layer_whole =
                |part: &str, rows: usize, cols: usize| whole(file, &name(part), rows, cols);
            for part in config.required {
                let part = gains(file, &name(part));
                if file.tensor(&part).is_none() {
                    return Err(Error::format(format!("missing tensor: {part}")));
                }
            }

            let mixer = match spec.mixer {
                Mixer::Attention if spec.mla.is_some() => {
                    MixerWeights::Mla(mla(file, index, d, spec, config.indexer.as_ref())?)
                }
                Mixer::Attention if config.compress.is_some() => {
                    let shape = config.compress.expect("checked just above");
                    let indexer = config.indexer.as_ref();
                    let weights = CompressWeights::bind(file, index, d, spec, &shape, indexer)?;
                    MixerWeights::Compress(Box::new(weights))
                }
                Mixer::Attention if config.cca => {
                    MixerWeights::Cca(Box::new(cca(file, index, d, spec)?))
                }
                Mixer::Attention => {
                    let (q_dim, kv_dim) = (spec.q_dim(), spec.kv_dim());
                    let (v_dim, out_dim) = (spec.v_dim(), spec.out_dim());
                    let owns_kv = spec.owns_kv();
                    // Wider than the hidden state in a block that reads pairs.
                    let read = config.draft.as_ref().map_or(d, |draft| draft.reads(d));
                    // Query, key and value are separate tensors or one fused
                    // tensor. A layer that reads another layer's cache has
                    // only a query.
                    let (q, kv) = if file.tensor(&name("attn_qkv.weight")).is_some() {
                        let rows = q_dim + kv_dim + v_dim;
                        let fused = matrix(file, &name("attn_qkv.weight"), rows, d)?;
                        let bias = optional_vector(file, &name("attn_qkv.bias"), rows)?;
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
                            Some((part(q_dim, kv_dim), Some(part(q_dim + kv_dim, v_dim)))),
                        )
                    } else {
                        // With a gate for every output, each head's gate
                        // rows follow its query rows.
                        let gated = out_dim == q_dim
                            && file
                                .tensor(&name("attn_q.weight"))
                                .is_some_and(|tensor| tensor.rows() == 2 * q_dim);
                        let q_rows = if gated { 2 * q_dim } else { q_dim };
                        let q = layer_whole("attn_q", q_rows, read)?;
                        let kv = if owns_kv {
                            let k = layer_whole("attn_k", kv_dim, read)?;
                            // Gemma 4 may leave out the values, and then the
                            // keys serve as values. Those of K2 Horizon may
                            // come from experts.
                            let routed = config.value_routing.is_some()
                                && file.tensor(&name("attn_v_exps.weight")).is_some();
                            let v = match file.tensor(&name("attn_v.weight")) {
                                None if config.value_norm && v_dim == kv_dim => None,
                                None if routed => None,
                                _ => Some(layer_whole("attn_v", v_dim, read)?),
                            };
                            Some((k, v))
                        } else {
                            None
                        };
                        (q, kv)
                    };
                    let unit_qk = config.unit_qk && spec.rope_dims > 0;
                    let qk_norm = |part: &str, heads: usize| match unit_qk {
                        true => Ok(Some(HeadNorm::unit(spec.head_dim))),
                        false => {
                            let (kind, head_dim) = (config.qk_norms, spec.head_dim);
                            HeadNorm::bind(file, &name(part), kind, heads, head_dim)
                        }
                    };
                    let values = match &kv {
                        Some(_) if config.first_values => Some(first_value_heads(
                            file,
                            index,
                            d,
                            spec.n_head_kv,
                            first_heads,
                        )?),
                        Some((_, v)) => {
                            let projected = v.is_some();
                            values(file, index, d, spec, config.value_routing, projected)?
                        }
                        None => None,
                    };
                    let own_value =
                        optional_vector(file, &name("attn_xsa_alpha.weight"), spec.n_head)?;
                    if v_dim != kv_dim && (values.is_some() || own_value.is_some()) {
                        return Err(Error::unsupported(format!(
                            "layer {index}: such values with another width than the keys"
                        )));
                    }
                    MixerWeights::Attention(AttentionWeights {
                        q,
                        kv: if owns_kv { kv } else { None },
                        q_norm: qk_norm("attn_q_norm", spec.n_head)?,
                        k_norm: qk_norm("attn_k_norm", spec.n_head_kv)?,
                        gate: match file.tensor(&name("attn_gate.weight")) {
                            Some(_) => Some(output_gate(file, &name("attn_gate"), d, spec)?),
                            None => None,
                        },
                        sub_norm: optional_vector(file, &name("attn_sub_norm.weight"), out_dim)?,
                        sinks: optional_vector(file, &name("attn_sinks.weight"), spec.n_head)?,
                        values: values.map(Box::new),
                        own_value,
                        out: layer_whole(config.attn_out, d, out_dim)?,
                        indexer: match (spec.own_index(index), &config.indexer) {
                            (Some(own), Some(shape)) => {
                                let ratio = own.ratio;
                                let weights =
                                    IndexerWeights::bind(file, index, d, None, shape, ratio)?;
                                Some(Box::new(weights))
                            }
                            _ => None,
                        },
                        switched: match &config.switch {
                            Some(switch) => {
                                let map = |part: &str, rows: usize, cols: usize| {
                                    SwitchedMap::bind(file, &name(part), switch, rows, cols)
                                };
                                Some(Box::new([
                                    map("attn_q", q_dim, d)?,
                                    map("attn_k", kv_dim, d)?,
                                    map("attn_v", kv_dim, d)?,
                                    map("attn_output", d, q_dim)?,
                                ]))
                            }
                            None => None,
                        },
                    })
                }
                Mixer::Linear => MixerWeights::Linear(layer_whole("attn_output", d, d)?),
                Mixer::ShortConv => {
                    MixerWeights::ShortConv(short_conv(file, index, d, config.conv_kernel)?)
                }
                Mixer::Mamba(ssm) => MixerWeights::Mamba(Box::new(mamba(file, index, d, &ssm)?)),
                Mixer::DeltaNet(shape) => {
                    MixerWeights::Delta(Box::new(delta_net(file, index, d, &shape)?))
                }
                Mixer::Lightning(shape) => {
                    let dim = shape.heads * shape.width;
                    MixerWeights::Lightning(Box::new(LightningWeights {
                        qkv: layer_whole("attn_qkv", 3 * dim, d)?,
                        gate: layer_whole("attn_gate", dim, d)?,
                        norm: vector(file, &name("attn_norm_2.weight"), dim)?,
                        out: layer_whole("attn_output", d, dim)?,
                        decays: decays(shape.heads, layer, config.n_layer),
                    }))
                }
                Mixer::Rwkv6 | Mixer::Rwkv7 => {
                    let rwkv = config.rwkv.expect("RWKV blocks have settings");
                    MixerWeights::Rwkv(Box::new(time_mix(file, index, spec.mixer, d, &rwkv)?))
                }
                Mixer::None => MixerWeights::None,
            };
            let beside = match spec.beside {
                Some(Beside::Mamba(ssm)) => {
                    let weights = mamba(file, index, d, &ssm)?;
                    Some(BesideWeights::Mamba(Box::new(weights)))
                }
                Some(Beside::ShortConv) => {
                    let weights = short_conv(file, index, d, config.conv_kernel)?;
                    let share = vector(file, &name("local_mix.weight"), d)?;
                    Some(BesideWeights::ShortConv(Box::new((weights, share))))
                }
                None => None,
            };

            // Mamba and Mamba 2 blocks are their mixer alone, and so are most
            // of Nemotron-H's. Granite 4.0 H gives its Mamba blocks a
            // feed-forward network.
            let alone = matches!(spec.mixer, Mixer::Mamba(_)) || config.halves;
            let bare = match spec.mixer {
                _ if spec.bare => true,
                Mixer::None => false,
                _ => alone && file.tensor(&name("ffn_norm.weight")).is_none(),
            };
            let ffn = match &config.routing {
                _ if bare => FeedForward::None,
                // RWKV blocks end with a channel mix.
                _ if channel_mixing => {
                    let mix = channel_mix(file, index, d, spec.mixer)?;
                    spec.n_ff = mix.key.rows;
                    FeedForward::ChannelMix(Box::new(mix))
                }
                Some(routing)
                    if !config.experts_beside
                        && file.tensor(&name("ffn_gate_inp.weight")).is_some() =>
                {
                    let mut experts = mixture(file, index, d, routing, spec, config.ungated)?;
                    if index < config.hash_layers {
                        let table = ExpertTable::bind(
                            file,
                            index,
                            (spec.experts_used, experts.count()),
                            config.n_vocab,
                        )?;
                        experts.by_token = Some(table);
                    }
                    // Grok 2 has a plain network beside its experts.
                    let down = file.tensor(&name("ffn_down.weight"));
                    if let (None, Some(tensor)) = (&experts.shared, down) {
                        let sizes = [d, tensor.cols()];
                        let network = dense(file, &name("ffn"), "", sizes, config.ungated)?;
                        experts.shared = Some((network, None));
                    }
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
                    let mut network = dense(file, &name("ffn"), "", sizes, config.ungated)?;
                    if let Some(switch) = &config.switch {
                        let map = |part: &str, rows: usize, cols: usize| {
                            SwitchedMap::bind(file, &name(part), switch, rows, cols)
                        };
                        network.switched = Some(Box::new([
                            map("ffn_gate", spec.n_ff, d)?,
                            map("ffn_up", spec.n_ff, d)?,
                            map("ffn_down", d, spec.n_ff)?,
                        ]));
                    }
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

            let experts_beside = match &config.routing {
                Some(routing) if config.experts_beside => {
                    let experts = mixture(file, index, d, routing, spec, config.ungated)?;
                    // The scratch fits the block's own network.
                    if experts.shared.is_some() {
                        return Err(Error::format(format!(
                            "layer {index}: a shared expert beside a network"
                        )));
                    }
                    let norm = norm(file, &name("ffn_norm_exps"), d)?;
                    Some(Box::new((norm, experts)))
                }
                _ if config.experts_beside => {
                    return Err(Error::format("a model with experts needs their number"));
                }
                _ => None,
            };

            // RWKV's layer norms always have biases.
            if channel_mixing {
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
            // under the usual name of the first where all blocks are halves.
            let ffn_norm = match spec.mixer {
                Mixer::None if config.halves => config.attn_norm,
                _ => config.ffn_norm,
            };
            let ffn_tensor = gains(file, &name(ffn_norm));
            let shares = config.parallel && file.tensor(&ffn_tensor).is_none();
            let mut ffn_norm = if bare || shares || !config.pre_norms {
                None
            } else {
                Some(part_norm(ffn_norm)?)
            };
            // Voxtral Realtime scales what its networks read by one plus a
            // small network of its delay, the same for every row, which goes
            // into the gains.
            if let (Some(delay), Some(norm)) = (config.realtime_delay, ffn_norm.as_mut()) {
                if let Some(scale) = delay_scale(file, &name, d, delay)? {
                    for (gain, scale) in norm.gain.iter_mut().zip(&scale) {
                        *gain *= 1.0 + scale;
                    }
                }
            }
            // Blocks that normalize only what they put out must do that.
            let post_norm = |part: &str| -> Result<Option<Vec<f32>>> {
                let part = gains(file, &name(part));
                match normed {
                    true => optional_vector(file, &part, d),
                    false => vector(file, &part, d).map(Some),
                }
            };
            let [attn_post_norm, ffn_post_norm] = config.post_norms;
            let attn_post_norm = match config.ffn_norm == attn_post_norm {
                _ if config.unit_post_norm => Some(vec![1.0; d]),
                true => None,
                false => post_norm(attn_post_norm)?,
            };
            let ffn_post_norm = post_norm(ffn_post_norm)?;
            let half_scales = [
                half_scale(file, &name("attn_output"), attn_post_norm.is_some())?,
                half_scale(file, &name("ffn_down"), ffn_post_norm.is_some())?,
            ];
            let joins = joins(file, index, d, spec, half_scales, config.residual_scale)?;
            if joins.is_some() && (config.hyper.is_some() || config.altup) {
                return Err(Error::unsupported(format!(
                    "layer {index}: factors on what joins several residual streams"
                )));
            }
            let output_scale = optional_vector(file, &name("layer_output_scale.weight"), 1)?;
            widths.push((spec.n_ff, spec.n_ff_expert));
            layers.push(Arc::new(Layer {
                attn_norm: match config.pre_norms && spec.mixer != Mixer::None {
                    // The norm of the embeddings may be all the first block
                    // has.
                    true if config.embedding_norm
                        && index == 0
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
                ffn_post_norm,
                experts_beside,
                joins,
                taps: match spec.taps.len() {
                    0 => None,
                    count => {
                        let down = from_width(file, &name("mudd_down"), d)?;
                        let up = layer_whole("mudd_up", 2 * count, down.rows)?;
                        Some(Box::new(Taps { down, up }))
                    }
                },
                per_layer: per_layer_weights,
                output_scale: output_scale.map(|scale| scale[0]),
                visual: match config.visual_experts {
                    true => Visual::bind(file, &name, spec, d)?,
                    false => None,
                },
            }));
        }
        let extras = Extras::bind(file, config, &layers, token_embd)?;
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
            extras,
        })
    }
}

/// The token embeddings and the output matrix. Both are empty in blocks
/// without a vocabulary, which read and write rows alone.
fn ends(file: &Gguf, config: &mut Config, vocab_rows: usize) -> Result<(Matrix, Linear)> {
    let d = config.n_embd;
    if config.n_vocab == 0 {
        let none = Matrix {
            ty: TensorType::F32,
            rows: 0,
            cols: d,
            offset: 0,
            row_bytes: 0,
            scales: None,
            fold: None,
        };
        let output = Linear {
            matrix: none,
            first_row: 0,
            rows: 0,
            bias: None,
        };
        return Ok((none, output));
    }
    let token_embd = match file.tensor("output.weight") {
        Some(_) => table(file, "token_embd.weight", vocab_rows, d)?,
        None => matrix(file, "token_embd.weight", vocab_rows, d)?,
    };
    let mut scored = config.n_vocab;
    let output = match file.tensor("output.weight") {
        Some(tensor) if config.scored != Scored::All && tensor.rows() < scored => {
            scored = tensor.rows();
            config.masked_tokens = match config.scored {
                Scored::Last => 0..config.n_vocab - scored,
                _ => scored..config.n_vocab,
            };
            matrix(file, "output.weight", scored, d)?
        }
        Some(_) if !config.output_embeds => matrix(file, "output.weight", vocab_rows, d)?,
        _ => token_embd,
    };
    let output = Linear {
        matrix: output,
        first_row: 0,
        rows: scored,
        bias: optional_vector(file, "output.bias", scored)?,
    };
    Ok((token_embd, output))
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
            extras: Extras::default(),
        }
    }
}

/// Binds the compressed convolutional attention of layer `index`. Queries,
/// keys and values are separate tensors or one fused tensor.
fn cca(file: &Gguf, index: usize, d: usize, spec: &LayerSpec) -> Result<CcaWeights> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let (q_dim, kv_dim, width) = (spec.q_dim(), spec.kv_dim(), spec.head_dim);
    let channels = q_dim + kv_dim;
    let [q, k, v] = if file.tensor(&name("attn_qkv.weight")).is_some() {
        let fused = matrix(file, &name("attn_qkv.weight"), q_dim + 2 * kv_dim, d)?;
        let part = |first_row: usize, rows: usize| Linear {
            matrix: fused,
            first_row,
            rows,
            bias: None,
        };
        [
            part(0, q_dim),
            part(q_dim, kv_dim),
            part(q_dim + kv_dim, kv_dim),
        ]
    } else {
        [
            whole(file, &name("attn_q"), q_dim, d)?,
            whole(file, &name("attn_k"), kv_dim, d)?,
            whole(file, &name("attn_v"), kv_dim, d)?,
        ]
    };
    // A matrix per head and tap, back to back.
    let part = name("cca_conv_grp.weight");
    let (tensor, ty) = supported(file, &part)?;
    if tensor.shape() != Some([width, width, channels / width, 2]) {
        return Err(Error::format(format!(
            "tensor {part} has shape {:?}",
            tensor.dims
        )));
    }
    let groups = Matrix {
        ty,
        rows: 2 * channels,
        cols: width,
        offset: tensor.offset,
        row_bytes: ty
            .row_bytes(width)
            .ok_or_else(|| Error::format(format!("tensor {part} has a bad row size")))?,
        scales: None,
        fold: None,
    };
    Ok(CcaWeights {
        q,
        k,
        v,
        conv: vector(file, &name("ssm_conv1d.weight"), 2 * channels)?,
        conv_bias: vector(file, &name("ssm_conv1d.bias"), channels)?,
        groups,
        groups_bias: vector(file, &name("cca_conv_grp.bias"), channels)?,
        temperature: vector(file, &name("cca_temp.weight"), spec.n_head_kv)?,
        out: whole(file, &name("attn_output"), d, q_dim)?,
    })
}

/// Binds what makes the values of layer `index` more than a projection of
/// its input, when something does. `projected` says that there is a value
/// projection.
fn values(
    file: &Gguf,
    index: usize,
    d: usize,
    spec: &LayerSpec,
    routing: Option<Routing>,
    projected: bool,
) -> Result<Option<Values>> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let has = |part: &str| file.tensor(&name(part)).is_some();
    if let Some(routing) = routing.filter(|_| !projected) {
        let (count, rows) = (routing.count, spec.kv_dim());
        return Ok(Some(Values::Experts(ValueExperts {
            routing,
            // Its bias is not added to the scores.
            router: Linear {
                matrix: matrix(file, &name("attn_v_gate.weight"), count, d)?,
                first_row: 0,
                rows: count,
                bias: None,
            },
            choice_bias: optional_vector(file, &name("attn_v_gate.bias"), count)?,
            experts: ExpertMatrix {
                matrix: stacked(file, &name("attn_v_exps.weight"), count, rows, d)?,
                rows,
                stride: rows,
                offset: 0,
            },
        })));
    }
    if has("attn_vres_lambda.weight") {
        let lambda = vector(file, &name("attn_vres_lambda.weight"), 1)?[0];
        return Ok(Some(Values::Residual(1.0 / (1.0 + (-lambda).exp()))));
    }
    if has("attn_ve_gate.weight") {
        let gate = whole(file, &name("attn_ve_gate"), spec.n_head_kv, d)?;
        return Ok(Some(Values::Embedded(gate)));
    }
    Ok(None)
}

/// Binds what the values of the first block add to the `heads` value heads
/// of block `index` (Quark). `first_heads` is how many the first block has.
fn first_value_heads(
    file: &Gguf,
    index: usize,
    d: usize,
    heads: usize,
    first_heads: usize,
) -> Result<Values> {
    if index == 0 {
        return Ok(Values::First);
    }
    let name = |part: &str| format!("blk.{index}.attn_value_res_{part}");
    Ok(Values::AfterFirst(FirstValues {
        parts: whole(file, &name("z"), heads * (1 + first_heads), d)?,
        always: vector(file, &name("lambda.weight"), heads * first_heads)?,
        heads: first_heads,
    }))
}

/// Binds the short convolution of block `index`, which reads `taps`
/// positions.
fn short_conv(file: &Gguf, index: usize, d: usize, taps: usize) -> Result<ConvWeights> {
    let name = |part: &str| format!("blk.{index}.shortconv.{part}");
    let kernel = taps_first(file, &name("conv.weight"), taps, d)?;
    let in_proj = whole(file, &name("in_proj"), 3 * d, d)?;
    let part = |index: usize| Linear {
        matrix: in_proj.matrix,
        first_row: index * d,
        rows: d,
        bias: in_proj
            .bias
            .as_ref()
            .map(|bias| bias[index * d..(index + 1) * d].to_vec()),
    };
    Ok(ConvWeights {
        b: part(0),
        c: part(1),
        x: part(2),
        kernel,
        out_proj: whole(file, &name("out_proj"), d, d)?,
    })
}

/// Binds the time mixing of RWKV block `index`.
fn time_mix(file: &Gguf, index: usize, mixer: Mixer, d: usize, rwkv: &Rwkv) -> Result<TimeMix> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let wide = |part: &str, rows: usize| whole(file, &name(part), rows, d);
    let version = if mixer == Mixer::Rwkv6 {
        TimeMixVersion::V6(time_mix6(file, index, d, rwkv.qwen)?)
    } else {
        TimeMixVersion::V7(time_mix7(file, index, d)?)
    };
    // The distillations of Qwen may leave out the norm of the heads, and the
    // one of RWKV-6 does.
    let norm = file.tensor(&name("time_mix_ln.weight")).is_some();
    let normed = !rwkv.qwen || (norm && mixer == Mixer::Rwkv7);
    let kv_dim = rwkv.kv_heads * rwkv.head_size;
    Ok(TimeMix {
        receptance: wide("time_mix_receptance", d)?,
        key: wide("time_mix_key", kv_dim)?,
        value: wide("time_mix_value", kv_dim)?,
        output: wide("time_mix_output", d)?,
        head_norm: match normed {
            true => Some((
                vector(file, &name("time_mix_ln.weight"), d)?,
                vector(file, &name("time_mix_ln.bias"), d)?,
            )),
            false => None,
        },
        version,
    })
}

/// Binds the parts of RWKV-6's time mixing in block `index`.
fn time_mix6(file: &Gguf, index: usize, d: usize, qwen: bool) -> Result<TimeMix6> {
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
        first: match qwen {
            true => None,
            false => Some(vector(file, &name("time_mix_first.weight"), d)?),
        },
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
    let gate = match file.tensor(&name("time_mix_g1.weight")) {
        Some(_) => Some(low_rank("g")?),
        None => None,
    };
    let value_mix = match index {
        0 => None,
        _ => {
            let (v1, v2) = low_rank("v")?;
            Some((base("v")?, v1, v2))
        }
    };
    let parts = if gate.is_some() { 6 } else { 5 };
    Ok(TimeMix7 {
        lerp: vector(file, &name("time_mix_lerp_fused.weight"), parts * d)?,
        w0: base("w")?,
        w1,
        w2,
        a0: base("a")?,
        a1,
        a2,
        value_mix,
        gate,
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
    if outer_scale(file, &part("up")).is_some() {
        return Err(Error::unsupported("matrices with scales of their own"));
    }
    Ok(Dense {
        sub_norm: optional_vector(file, &format!("{}.weight", part("sub_norm")), n_ff)?,
        divisors: optional_vector(file, &format!("{prefix}.act{suffix}.scales"), n_ff)?,
        ..Dense::plain(gate, up, whole(file, &part("down"), d, n_ff)?)
    })
}

/// Binds the gate `name` on a layer's attention output: one row per head, or
/// one per element. The bias of the latter may be one value per head (Beam),
/// which every element of the head then gets.
fn output_gate(file: &Gguf, name: &str, d: usize, spec: &LayerSpec) -> Result<Linear> {
    let (n_head, out_dim) = (spec.n_head, spec.out_dim());
    let rows = match file.tensor(&format!("{name}.weight")) {
        Some(tensor) if tensor.rows() == out_dim => out_dim,
        _ => n_head,
    };
    let bias = format!("{name}.bias");
    let per_head = file
        .tensor(&bias)
        .is_some_and(|tensor| tensor.n_elements() == n_head);
    if rows == n_head || !per_head {
        return whole(file, name, rows, d);
    }
    let bias = vector(file, &bias, n_head)?;
    let each = |value: &f32| std::iter::repeat_n(*value, spec.value_width());
    Ok(Linear {
        matrix: matrix(file, &format!("{name}.weight"), rows, d)?,
        first_row: 0,
        rows,
        bias: Some(bias.iter().flat_map(each).collect()),
    })
}

/// How the halves of layer `index` join the hidden state: with the factors
/// of its shape, with those that the file keeps apart from the halves' last
/// matrices (`half_scales`), or with those that it learned (Muse Spark,
/// ZAYA1, Limite). `scale` multiplies every output.
fn joins(
    file: &Gguf,
    index: usize,
    d: usize,
    spec: &LayerSpec,
    half_scales: [f32; 2],
    scale: f32,
) -> Result<Option<Box<Joins>>> {
    let name = |half: &str, part: &str| format!("blk.{index}.{half}_{part}");
    let has = |half: &str, part: &str| file.tensor(&name(half, part)).is_some();
    let alphas = ["attn", "ffn"].map(|half| has(half, "resid_alpha.weight"));
    let scaled = has("attn", "resid_scale.weight");
    let plain = [spec.attn_scales, spec.ffn_scales, half_scales] == [[1.0; 2]; 3];
    if plain && alphas == [false; 2] && !scaled {
        return Ok(None);
    }
    let join = |number: usize, half: &str, [stream, branch]: [f32; 2]| -> Result<Join> {
        let scale = branch * half_scales[number] * scale;
        // A factor for each channel, times one for all of them.
        let each = |part: &str, scale: f32| -> Result<Factor> {
            let mut factors = vector(file, &name(half, part), d)?;
            factors.iter_mut().for_each(|factor| *factor *= scale);
            Ok(Factor::Each(factors))
        };
        let mut join = Join {
            stream: Factor::One(stream),
            shift: Vec::new(),
            branch: Factor::One(scale),
        };
        if alphas[number] {
            join.stream = each("resid_alpha.weight", stream)?;
            join.branch = each("resid_beta.weight", scale)?;
        } else if scaled {
            let keep = name(half, "resid_scale.weight");
            let single = file.tensor(&keep).is_some_and(|t| t.n_elements() == 1);
            join.stream = match single {
                true => Factor::One(vector(file, &keep, 1)?[0] * stream),
                false => each("resid_scale.weight", stream)?,
            };
            let shift = optional_vector(file, &name(half, "resid_scale.bias"), d)?;
            join.shift = shift.unwrap_or_default();
            if has(half, "res_scale_hs.weight") {
                join.branch = each("res_scale_hs.weight", scale)?;
            }
        }
        Ok(join)
    };
    Ok(Some(Box::new(Joins {
        attn: join(0, "attn", spec.attn_scales)?,
        ffn: join(1, "ffn", spec.ffn_scales)?,
    })))
}

/// Binds the mixture of experts of layer `index` with all that belongs to
/// it, and sets the width of its experts.
fn mixture(
    file: &Gguf,
    index: usize,
    d: usize,
    routing: &Routing,
    spec: &mut LayerSpec,
    ungated: bool,
) -> Result<Experts> {
    let mut experts = experts(file, index, d, routing, ungated)?;
    let (count, used) = (experts.count(), spec.experts_used);
    if used == 0 || used > count || (routing.groups > 1 && count != routing.count) {
        return Err(Error::format(format!(
            "layer {index}: {used} of {count} experts per token"
        )));
    }
    if routing.normed && experts.latent.is_none() {
        return Err(Error::unsupported(format!(
            "layer {index}: such a router for experts without a space of their own"
        )));
    }
    if let Some(shape) = routing.chunks {
        let chunks = count / shape.size;
        if count % shape.size != 0 || chunks < used || !experts.usual(count) {
            return Err(Error::format(format!(
                "layer {index}: {used} of {count} experts in chunks of {}",
                shape.size
            )));
        }
        let chunks = chunk_experts(file, index, d, chunks, &experts.router)?;
        experts.chunks = Some(Box::new(chunks));
    }
    spec.n_ff_expert = experts.widest();
    Ok(experts)
}

/// Binds the `count` chunk experts of layer `index` (GroveMoE), which are
/// plain ones. `router` is that of the experts they belong to.
fn chunk_experts(
    file: &Gguf,
    index: usize,
    d: usize,
    count: usize,
    router: &Linear,
) -> Result<Experts> {
    let name = |part: &str| format!("blk.{index}.ffn_{part}_chexps.weight");
    let n_ff = file.tensor(&name("down")).map_or(0, TensorInfo::cols);
    let each = |part: &str, rows: usize, cols: usize| -> Result<ExpertMatrix> {
        Ok(ExpertMatrix {
            matrix: stacked(file, &name(part), count, rows, cols)?,
            rows,
            stride: rows,
            offset: 0,
        })
    };
    let gate = Some(each("gate", n_ff, d)?);
    let (up, down) = (each("up", n_ff, d)?, each("down", d, n_ff)?);
    Ok(Experts::plain(router.clone(), gate, up, down))
}

/// Binds the space that the experts of layer `index` work in, when they have
/// one. Files name its projections in two ways. `early` is that of the
/// [`Routing`].
fn latent(file: &Gguf, index: usize, d: usize, early: bool) -> Result<Option<Latent>> {
    let name = |part: &str| format!("blk.{index}.{part}");
    for space in ["ffn_latent", "ffn_routed"] {
        let Some(tensor) = file.tensor(&name(&format!("{space}_down.weight"))) else {
            continue;
        };
        let width = tensor.rows();
        // What the norm is of depends on what they read.
        let norm = name("ffn_pre_exp_norm.weight");
        let (norm, early_norm) = match early {
            true => (None, Some(vector(file, &norm, d)?)),
            false => (optional_vector(file, &norm, width)?, None),
        };
        let own = name(&format!("{space}_norm.weight"));
        let sum_norm = match file.tensor(&own) {
            Some(_) => Some(vector(file, &own, width)?),
            None => optional_vector(file, &name("ffn_routed_norm.weight"), width)?,
        };
        return Ok(Some(Latent {
            down: whole(file, &name(&format!("{space}_down")), width, d)?,
            up: whole(file, &name(&format!("{space}_up")), d, width)?,
            norm,
            early_norm,
            sum_norm,
        }));
    }
    Ok(None)
}

/// Binds the experts of layer `index`, and its shared expert if it has one.
/// `routing` has the most experts of any layer, and this one may have fewer
/// (Nemotron 3 Puzzle).
pub(super) fn experts(
    file: &Gguf,
    index: usize,
    d: usize,
    routing: &Routing,
    ungated: bool,
) -> Result<Experts> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let count = routing.count;
    let down = file.tensor(&name("ffn_down_exps.weight")).ok_or_else(|| {
        Error::format(format!("missing tensor: {}", name("ffn_down_exps.weight")))
    })?;
    let n_ff = down.cols();
    let depth = DepthRouter::bind(file, index, count)?;
    let count = match (file.tensor(&name("ffn_gate_inp.weight")), &depth) {
        // A router with more to it scores the experts later.
        (Some(router), None) => router.rows().min(count),
        _ => count,
    };
    let latent = latent(file, index, d, routing.early)?;
    if depth.is_some() && latent.is_some() {
        return Err(Error::unsupported(format!(
            "layer {index}: experts in a space of their own, behind routers with a state"
        )));
    }
    // What the experts read and put out.
    let width = latent.as_ref().map_or(d, |latent| latent.down.rows);
    // Gate and up are separate tensors, or one with each expert's gate
    // rows followed by its up rows.
    let fused = file.tensor(&name("ffn_gate_up_exps.weight")).is_some();
    let scale = |part: &str| match outer_scale(file, &name(part)) {
        Some(tensor) => vector(file, &tensor.name, count).map(Some),
        None => Ok(None),
    };
    let scales = if fused {
        let shared = scale("ffn_gate_up_exps")?;
        [shared.clone(), shared, scale("ffn_down_exps")?]
    } else {
        [
            scale("ffn_gate_exps")?,
            scale("ffn_up_exps")?,
            scale("ffn_down_exps")?,
        ]
    };
    let (gate, up) = if fused {
        let part = name("ffn_gate_up_exps.weight");
        let fused = stacked(file, &part, count, 2 * n_ff, width)?;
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
                matrix: stacked(file, &name(part), count, n_ff, width)?,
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
    let biases = if file.tensor(&name("ffn_down_exps.bias")).is_some() {
        Some([
            matrix(file, &name("ffn_gate_exps.bias"), count, n_ff)?,
            matrix(file, &name("ffn_up_exps.bias"), count, n_ff)?,
            matrix(file, &name("ffn_down_exps.bias"), count, width)?,
        ])
    } else {
        None
    };
    let down = ExpertMatrix {
        matrix: stacked(file, &name("ffn_down_exps.weight"), count, width, n_ff)?,
        rows: width,
        stride: width,
        offset: 0,
    };
    // The router's bias, when it has one, is added to every score.
    let router_rows = depth.as_ref().map_or(count, |depth| depth.norm.len());
    let router = whole(file, &name("ffn_gate_inp"), router_rows, d)?;
    Ok(Experts {
        choice_bias: match &depth {
            Some(_) => None,
            None => optional_vector(file, &name("exp_probs_b.bias"), count)?,
        },
        media_bias: optional_vector(file, &name("exp_probs_b_vl.bias"), count)?,
        depth: depth.map(Box::new),
        biases,
        scales,
        shared,
        latent,
        post_norm: expert_norm(file, &name("ffn_post_exp_norm.weight"), count, width)?,
        shared_norm: optional_vector(file, &name("ffn_post_shexp_norm.weight"), d)?,
        ..Experts::plain(router, gate, up, down)
    })
}

/// Binds the norm of what `count` experts put out, when they have one: gains
/// for all of them, or a row for each.
fn expert_norm(file: &Gguf, name: &str, count: usize, width: usize) -> Result<Option<ExpertNorm>> {
    Ok(match file.tensor(name) {
        None => None,
        Some(tensor) if tensor.n_elements() == width => {
            Some(ExpertNorm::Shared(vector(file, name, width)?))
        }
        Some(_) => Some(ExpertNorm::Each(matrix(file, name, count, width)?)),
    })
}

/// Reads the kernel of a short convolution over `channels` channels. It is
/// stored channel by channel, and the convolution reads it tap by tap.
pub(super) fn taps_first(
    file: &Gguf,
    name: &str,
    taps: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let stored = vector(file, name, taps * channels)?;
    let mut kernel = vec![0.0; taps * channels];
    for channel in 0..channels {
        for tap in 0..taps {
            kernel[tap * channels + channel] = stored[channel * taps + tap];
        }
    }
    Ok(kernel)
}

/// Binds the delta net of layer `index`.
fn delta_net(file: &Gguf, index: usize, d: usize, shape: &DeltaNet) -> Result<DeltaWeights> {
    match shape.kind {
        DeltaKind::Gated => gated_delta_net(file, index, d, shape),
        DeltaKind::Kimi { .. } => kimi_delta(file, index, d, shape),
        DeltaKind::Products { .. } => delta_products(file, index, d, shape),
    }
}

/// Binds NemoChonk's delta products. Queries, keys and values have maps of
/// their own, and their convolutions are one tensor. The keys, values and
/// betas of a token's first correction come before those of the next.
fn delta_products(file: &Gguf, index: usize, d: usize, shape: &DeltaNet) -> Result<DeltaWeights> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let (heads, value_dim, channels) = (shape.heads, shape.value_dim(), shape.conv_channels());
    let (key_dim, updates) = (heads * shape.width, shape.updates());
    let conv = name("ssm_conv1d.weight");
    let kernel = taps_first(file, &conv, shape.conv_kernel, channels)?;
    let mut inputs = Vec::with_capacity(3);
    let mut before = 0;
    for (part, width) in [
        ("attn_q", key_dim),
        ("attn_k", updates * key_dim),
        ("attn_v", updates * value_dim),
    ] {
        let taps = kernel.chunks_exact(channels);
        inputs.push(DeltaInput {
            map: whole(file, &name(part), width, d)?,
            conv: taps
                .flat_map(|tap| tap[before..before + width].iter().copied())
                .collect(),
        });
        before += width;
    }
    let map = |part: &str, rows: usize| -> Result<Factored> {
        Ok(Factored {
            down: None,
            up: whole(file, &name(part), rows, d)?,
        })
    };
    Ok(DeltaWeights {
        inputs,
        z: map("attn_gate", value_dim)?,
        gates: DeltaGates::Apart(
            whole(file, &name("ssm_beta"), shape.betas(), d)?,
            map("ssm_alpha", heads)?,
        ),
        alpha_bias: vector(file, &name("ssm_dt.bias"), heads)?,
        write: None,
        rates: vector(file, &name("ssm_a.weight"), heads)?,
        conv_bias: vec![0.0; channels],
        norm: vector(file, &name("ssm_norm.weight"), value_dim)?,
        out: whole(file, &name("attn_output"), d, value_dim)?,
    })
}

/// Binds Kimi's delta attention. Queries, keys and values have a convolution
/// each, and projections that may be fused into one tensor. What the decays
/// are made of comes from one map, or from two through a rank. So does the
/// output gate.
fn kimi_delta(file: &Gguf, index: usize, d: usize, shape: &DeltaNet) -> Result<DeltaWeights> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let (heads, width, all) = (shape.heads, shape.width, shape.value_dim());
    let fused = match file.tensor(&name("attn_qkv.weight")) {
        Some(_) => Some(whole(file, &name("attn_qkv"), 3 * all, d)?),
        None => None,
    };
    let input = |part: usize, letter: &str| -> Result<DeltaInput> {
        let map = match &fused {
            Some(fused) => Linear {
                matrix: fused.matrix,
                first_row: part * all,
                rows: all,
                bias: fused
                    .bias
                    .as_ref()
                    .map(|bias| bias[part * all..(part + 1) * all].to_vec()),
            },
            None => whole(file, &name(&format!("attn_{letter}")), all, d)?,
        };
        let conv = name(&format!("ssm_conv1d_{letter}.weight"));
        Ok(DeltaInput {
            map,
            conv: taps_first(file, &conv, shape.conv_kernel, all)?,
        })
    };
    let factored = |part: &str| -> Result<Factored> {
        let (first, second) = (name(&format!("{part}_a")), name(&format!("{part}_b")));
        let has = |name: &str| file.tensor(&format!("{name}.weight")).is_some();
        match (has(&first), has(&second)) {
            (_, true) => Ok(Factored {
                down: Some(whole(file, &first, shape.rank, d)?),
                up: whole(file, &second, all, shape.rank)?,
            }),
            (true, false) => Ok(Factored {
                down: None,
                up: whole(file, &first, all, d)?,
            }),
            // Kimi K3 calls it by the part alone.
            (false, false) => Ok(Factored {
                down: None,
                up: whole(file, &name(part), all, d)?,
            }),
        }
    };
    let mut rates = vector(file, &name("ssm_a"), heads)?;
    let softplus = DeltaKind::Kimi {
        decay: Decay::Softplus,
    };
    if shape.kind != softplus {
        // Ling 3's files have these rates as they are, and those of Kimi K3
        // and Raon 1 below zero.
        rates.iter_mut().for_each(|rate| *rate = rate.abs());
    }
    Ok(DeltaWeights {
        inputs: vec![input(0, "q")?, input(1, "k")?, input(2, "v")?],
        z: factored("ssm_g")?,
        gates: DeltaGates::Apart(
            whole(file, &name("ssm_beta"), heads, d)?,
            factored("ssm_f")?,
        ),
        alpha_bias: vector(file, &name("ssm_dt.bias"), all)?,
        write: match file.tensor(&name("ssm_rda.weight")) {
            Some(_) => Some(whole(file, &name("ssm_rda"), heads, d)?),
            None => None,
        },
        rates,
        conv_bias: vec![0.0; all],
        norm: vector(file, &name("ssm_norm.weight"), width)?,
        out: whole(file, &name("attn_output"), d, all)?,
    })
}

/// Binds a gated delta net. Its projections are separate tensors, or fused in
/// pairs: queries, keys and values with the output gate, and betas with
/// alphas.
fn gated_delta_net(file: &Gguf, index: usize, d: usize, shape: &DeltaNet) -> Result<DeltaWeights> {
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
    let alone = |up: Linear| Factored { down: None, up };
    let gates = if has("ssm_ba.weight") {
        DeltaGates::Grouped(whole(file, &name("ssm_ba"), 2 * heads, d)?)
    } else if has("ssm_beta_alpha.weight") {
        let (beta, alpha) = halves("ssm_beta_alpha", heads, heads)?;
        DeltaGates::Apart(beta, alone(alpha))
    } else {
        let alpha = whole(file, &name("ssm_alpha"), heads, d)?;
        DeltaGates::Apart(whole(file, &name("ssm_beta"), heads, d)?, alone(alpha))
    };
    let conv = name("ssm_conv1d.weight");
    Ok(DeltaWeights {
        inputs: vec![DeltaInput {
            map: qkv,
            conv: taps_first(file, &conv, shape.conv_kernel, channels)?,
        }],
        z: alone(z),
        gates,
        alpha_bias: vector(file, &name("ssm_dt.bias"), heads)?,
        write: None,
        rates: vector(file, &name("ssm_a"), heads)?,
        conv_bias: vec![0.0; channels],
        norm: vector(file, &name("ssm_norm.weight"), shape.width)?,
        out: whole(file, &name("ssm_out"), d, value_dim)?,
    })
}

/// Binds the Mamba block of layer `index`. The input projection is split
/// the way llama.cpp reads it: the signal, then the gate, in Mamba 1. The
/// gate, then the signal with B and C, then the time steps, in Mamba 2.
pub(super) fn mamba(file: &Gguf, index: usize, d: usize, ssm: &Ssm) -> Result<MambaWeights> {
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
            norm_eps: None,
            out,
        });
    }
    let in_proj = matrix(file, &name("ssm_in.weight"), 2 * inner, d)?;
    let rank = ssm.dt_rank;
    let x_proj = matrix(file, &name("ssm_x.weight"), rank + 2 * state, inner)?;
    let plamo = ssm.plamo_heads > 0;
    let a = match plamo {
        true => vector(file, &name("ssm_a"), heads)?,
        false => {
            // Stored channel by channel. The scan reads them element by
            // element.
            let stored = vector(file, &name("ssm_a"), inner * state)?;
            let mut a = vec![0.0; inner * state];
            for channel in 0..inner {
                for element in 0..state {
                    a[element * inner + channel] = stored[channel * state + element];
                }
            }
            a
        }
    };
    // The time step, B and C, or in PLaMo 2 B, C and the time step.
    let first_rows = match plamo {
        true => [2 * state, 0, state],
        false => [0, rank, rank + state],
    };
    let norm_of = |part: &str| gains(file, &name(part));
    let normed = plamo || file.tensor(&norm_of("ssm_dt_norm")).is_some();
    Ok(MambaWeights {
        z: match plamo {
            true => rows_of(in_proj, 0, 2 * inner),
            false => rows_of(in_proj, inner, inner),
        },
        x: match plamo {
            true => rows_of(in_proj, 0, 2 * inner),
            false => rows_of(in_proj, 0, inner),
        },
        conv,
        conv_bias,
        low_rank: Some(LowRank {
            dt: rows_of(x_proj, first_rows[0], rank),
            b: rows_of(x_proj, first_rows[1], state),
            c: rows_of(x_proj, first_rows[2], state),
            gains: match normed {
                true => Some([
                    vector(file, &norm_of("ssm_dt_norm"), rank)?,
                    vector(file, &norm_of("ssm_b_norm"), state)?,
                    vector(file, &norm_of("ssm_c_norm"), state)?,
                ]),
                false => None,
            },
        }),
        dt: whole(file, &name("ssm_dt"), heads, rank)?,
        a,
        d: vector(file, &name("ssm_d"), heads)?,
        norm: None,
        norm_eps: None,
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
fn mla(
    file: &Gguf,
    index: usize,
    d: usize,
    spec: &LayerSpec,
    indexer: Option<&Indexer>,
) -> Result<MlaWeights> {
    let shape = spec.mla.expect("a latent attention layer has its shape");
    let name = |part: &str| format!("blk.{index}.{part}");
    let n_head = spec.n_head;
    let (rank, nope, value) = (shape.kv_rank, shape.nope_dims, shape.value_dims);
    let q_width = n_head * shape.key_dims();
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
    let gate = match file.tensor(&name("attn_gate.weight")) {
        Some(tensor) => {
            let rows = match tensor.rows() == n_head {
                true => n_head,
                false => n_head * value,
            };
            Some(whole(file, &name("attn_gate"), rows, d)?)
        }
        None => None,
    };
    let kv_a = match spec.owns_kv() {
        true => Some((
            whole(file, &name("attn_kv_a_mqa"), rank + shape.shared_dims, d)?,
            vector(file, &name("attn_kv_a_norm.weight"), rank)?,
        )),
        false => None,
    };
    let indexer = match (spec.own_index(index), indexer) {
        (Some(own), Some(shape)) => {
            let compressed = q_a.as_ref().map(|(q_a, _): &(Linear, _)| q_a.rows);
            let weights = IndexerWeights::bind(file, index, d, compressed, shape, own.ratio)?;
            Some(Box::new(weights))
        }
        _ => None,
    };
    Ok(MlaWeights {
        q_a,
        q,
        kv_a,
        k_norm: optional_vector(file, &name("attn_k_norm.weight"), shape.shared_dims)?,
        growth: growth(file, &name("attn_ssmax"), n_head)?,
        absorb,
        values,
        gate,
        sinks: optional_vector(file, &name("attn_sinks.weight"), n_head)?,
        out: whole(file, &name("attn_output"), d, n_head * value)?,
        indexer,
    })
}

/// Binds the factors on the queries of `heads` heads that grow with the
/// position, when there are some.
pub(super) fn growth(file: &Gguf, name: &str, heads: usize) -> Result<Option<Growth>> {
    match optional_vector(file, &format!("{name}.weight"), heads)? {
        Some(scale) => Ok(Some(Growth {
            scale,
            offset: vector(file, &format!("{name}.bias"), heads)?,
        })),
        None => Ok(None),
    }
}

/// What Voxtral Realtime's layer scales what its network reads by, less one,
/// where it has the network for it: `ffn_norm_ada_up` of the exact GELU of
/// `ffn_norm_ada_down` of a sinusoid of the delay, cosines then sines, as the
/// model's `TimeEmbedding` makes it. The sums are in double precision.
fn delay_scale(
    file: &Gguf,
    name: &dyn Fn(&str) -> String,
    d: usize,
    delay: usize,
) -> Result<Option<Vec<f32>>> {
    let down_name = name("ffn_norm_ada_down.weight");
    let Some(tensor) = file.tensor(&down_name) else {
        return Ok(None);
    };
    let hidden = tensor.rows();
    let down = matrix(file, &down_name, hidden, d)?;
    let up = matrix(file, &name("ffn_norm_ada_up.weight"), d, hidden)?;
    let half = d / 2;
    let mut time = vec![0.0f32; d];
    for i in 0..half {
        let frequency = (-(10_000f64).ln() * i as f64 / half as f64).exp() * delay as f64;
        time[i] = frequency.cos() as f32;
        time[half + i] = frequency.sin() as f32;
    }
    let map = file.mapping();
    let product = |matrix: &Matrix, x: &[f32]| -> Vec<f32> {
        let mut row = vec![0.0f32; matrix.cols];
        (0..matrix.rows)
            .map(|index| {
                matrix.read(map, index, &mut row);
                let sum: f64 = row
                    .iter()
                    .zip(x)
                    .map(|(&w, &v)| f64::from(w) * f64::from(v))
                    .sum();
                sum as f32
            })
            .collect()
    };
    let mut inner = product(&down, &time);
    kernels::best().gelu_exact(&mut inner);
    Ok(Some(product(&up, &inner)))
}

/// Binds a tensor that holds one `rows` by `cols` matrix per expert, as one
/// tall matrix.
pub(crate) fn stacked(
    file: &Gguf,
    name: &str,
    count: usize,
    rows: usize,
    cols: usize,
) -> Result<Matrix> {
    let (tensor, ty) = weights(file, name)?;
    if tensor.shape() != Some([cols, rows, count]) || tensor.n_elements() == 0 {
        return Err(Error::format(format!(
            "tensor {name} has shape {:?}, expected [{cols}, {rows}, {count}]",
            tensor.dims
        )));
    }
    let row_bytes = ty
        .row_bytes(cols)
        .ok_or_else(|| Error::format(format!("tensor {name} has a bad row size")))?;
    factored(
        name,
        Matrix {
            ty,
            rows: rows * count,
            cols,
            offset: tensor.offset,
            row_bytes,
            scales: RowScales::bind(file, (name, ty), rows * count, count)?,
            fold: tensor.fold,
        },
    )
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

/// Looks up a tensor and requires a type this engine computes with. 8-bit
/// floats have factors for their rows, which go with whole matrices only, and
/// so does a [`Fold`].
fn supported<'a>(file: &'a Gguf, name: &str) -> Result<(&'a TensorInfo, TensorType)> {
    match weights(file, name)? {
        (_, TensorType::F8E4M3) => Err(Error::unsupported(format!(
            "tensor {name} is in 8-bit floats"
        ))),
        (tensor, _) if tensor.fold.is_some() => Err(Error::unsupported(format!(
            "tensor {name} is stored folded (prism.hadamard)"
        ))),
        found => Ok(found),
    }
}

/// [`supported`] for a matrix, whose [`RowScales`] and [`Fold`] the caller
/// binds.
fn weights<'a>(file: &'a Gguf, name: &str) -> Result<(&'a TensorInfo, TensorType)> {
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
pub(crate) fn matrix(file: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    factored(name, table(file, name, rows, cols)?)
}

/// Refuses the matrix `name` if it is in 8-bit floats and the file does not
/// say what its rows are multiplied by.
fn factored(name: &str, matrix: Matrix) -> Result<Matrix> {
    match matrix.ty == TensorType::F8E4M3 && matrix.scales.is_none() {
        true => Err(Error::format(format!(
            "tensor {name} is in 8-bit floats and has no scale: convert the model again"
        ))),
        false => Ok(matrix),
    }
}

/// Like [`matrix`], for tables whose rows are looked up. Those may do without
/// factors.
pub(super) fn table(file: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    let (tensor, ty) = weights(file, name)?;
    if tensor.shape() != Some([cols, rows]) || rows == 0 || cols == 0 {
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
        scales: RowScales::bind(file, (name, ty), rows, 1)?,
        fold: tensor.fold,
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

/// The factor that a file may keep apart from `name`, the last matrix of one
/// half of a block. It is on the matrix's output, so it can only be taken as a
/// factor on what the half puts out when nothing else comes in between.
fn half_scale(file: &Gguf, name: &str, normalized: bool) -> Result<f32> {
    let Some(tensor) = outer_scale(file, name) else {
        return Ok(1.0);
    };
    let scale = &tensor.name;
    let biased = file.tensor(&format!("{name}.bias")).is_some();
    if normalized || biased || tensor.n_elements() != 1 {
        return Err(Error::unsupported(format!("the scale {scale}")));
    }
    Ok(vector(file, scale, 1)?[0])
}

/// Reads the norm `{name}.weight`, with `{name}.bias` when there is one.
pub(crate) fn norm(file: &Gguf, name: &str, len: usize) -> Result<Norm> {
    Ok(Norm {
        gain: vector(file, &gains(file, name), len)?,
        bias: optional_vector(file, &format!("{name}.bias"), len)?.unwrap_or_default(),
    })
}

/// Like [`norm`], for norms a model may leave out.
pub(super) fn optional_norm(file: &Gguf, name: &str, len: usize) -> Result<Option<Norm>> {
    match file.tensor(&gains(file, name)) {
        Some(_) => norm(file, name, len).map(Some),
        None => Ok(None),
    }
}

/// Reads the vector `name` of `len` elements as f32. A tensor of any shape
/// with that many elements will do.
pub(crate) fn vector(file: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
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

/// Reads the rotary divisors `name`, of which the layers use the first
/// `len`. Step 3.5 has some for pairs that none of those layers rotate.
fn divisors(file: &Gguf, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
    match file.tensor(name) {
        Some(tensor) if tensor.n_elements() > len => {
            let mut all = vector(file, name, tensor.n_elements())?;
            all.truncate(len);
            Ok(Some(all))
        }
        _ => optional_vector(file, name, len),
    }
}

/// Like [`vector`], for tensors a model may leave out.
pub(crate) fn optional_vector(file: &Gguf, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
    match file.tensor(name) {
        Some(_) => vector(file, name, len).map(Some),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;

    #[test]
    fn a_factor_may_be_apart_from_its_matrix() {
        let with = |values: &[f32], bias: bool, normalized: bool| {
            let mut builder = Builder::new();
            builder.tensor_f32("out.scale", &[values.len() as u64], values);
            if bias {
                builder.tensor_f32("out.bias", &[4], &[0.0; 4]);
            }
            let file = Gguf::from_bytes(builder.build()).unwrap();
            assert_eq!(half_scale(&file, "other", normalized).unwrap(), 1.0);
            half_scale(&file, "out", normalized)
        };
        assert_eq!(with(&[0.5], false, false).unwrap(), 0.5);
        // It is on the output of the matrix, so nothing may come after it but
        // the sum.
        assert!(with(&[0.5], true, false).is_err());
        assert!(with(&[0.5], false, true).is_err());
        assert!(with(&[0.5, 0.5], false, false).is_err());
    }
}
