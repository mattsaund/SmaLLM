//! The forward pass: token ids in, or rows in the place of their embeddings,
//! and next-token logits out.
//!
//! A [`Worker`] runs a model. It has the threads and the buffers, and works
//! for the conversations of one or more sessions (`session.rs`). What a model
//! keeps of a conversation is in its [`Context`]. One batch holds the next
//! tokens of one conversation, or those of several.
//!
//! Every block does the same two things:
//!
//! ```text
//! h      = norm(x)
//! x     += [norm] mix(h)                 attention or a short convolution
//! h      = norm(x)
//! x     += [norm] ((act(h * Wgate) * (h * Wup)) * Wdown)
//! ```
//!
//! Attention mixes in every visible earlier position:
//!
//! ```text
//! q k v  = h * Wq, h * Wk, h * Wv        (optional per-head norms)
//! q k    = rotate by position (RoPE)
//! a      = softmax(q . K) . V            over the visible positions
//! mix    = [gate] a * Wo
//! ```
//!
//! A short convolution (the LFM models) mixes in the last few positions:
//!
//! ```text
//! b c s  = h * Wb, h * Wc, h * Ws        two gates and a signal
//! y      = sum over taps i of kernel[i] * (b * s)[position - taps + 1 + i]
//! mix    = (c * y) * Wout
//! ```
//!
//! Gemma 4 also adds a small input of its own to every block, looked up per
//! token. DeepSeek's latent attention is in `forward/mla.rs`, and what only
//! some mixtures of experts have is in `forward/mixture.rs`. The differences
//! between architectures are all in [`Config`] and in which optional tensors
//! a layer has.
//!
//! A Mamba block mixes positions through a recurrent state instead, and
//! most Mamba models have no feed-forward network. `forward/mamba.rs` has
//! its math.

mod altup;
mod attend;
mod cca;
mod compress;
mod cross;
mod delta;
mod depth;
mod engram;
mod hyper;
mod indexer;
mod inkling;
mod join;
mod lightning;
mod mamba;
mod metis;
mod mixture;
mod mla;
mod passes;
mod pool;
mod residuals;
mod rows;
mod switch;
mod taps;
mod values;

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::kernels::{self, Kernels, exp_approx, tanh_approx};
use crate::threads::{ThreadPool, default_batch_threads, default_threads};

use super::Model;
use super::config::{Activation, Config, Gating, LayerSpec, Mixer, Rope, Routing, Temperature};
use super::context::Context;
use super::device::Devices;
use super::distance::slopes;
use super::draft::Smear;
use super::encoder::Stack;
use super::head_norm::HeadNorm;
use super::inputs::Inputs;
use super::matmul::{ActScratch, Engine, SharedOutput, TILE_BATCH, Target};
use super::media::is_media;
use super::pace::Pace;
use super::profile::{Phase, Profile, lap};
use super::rope::{RopeTables, rope_factors, rotate};
use super::rwkv::{self, RwkvScratch};
use super::session::SessionConfig;
use super::weights::{
    AttentionWeights, BesideWeights, ConvWeights, Dense, ExpertNorm, Experts, FeedForward, Linear,
    Matrix, MixerWeights, Norm, PerLayerInputs, PerLayerWeights, Values, Weights,
};
use altup::AltupScratch;
pub(super) use attend::Sight;
use attend::{Query, RelBias, attend};
use cca::CcaScratch;
pub(super) use cca::{CCA_ROWS, cca_kept};
use compress::CompressScratch;
use delta::DeltaScratch;
use depth::DepthScratch;
use engram::EngramScratch;
use hyper::HyperScratch;
use indexer::IndexerScratch;
use inkling::{Buffers, InklingScratch};
use lightning::LightningScratch;
pub(super) use lightning::decays;
use mamba::MambaScratch;
use metis::MetisScratch;
pub(super) use mixture::{group_by_expert, multiply_by_experts};
use mla::MlaScratch;
use passes::PassScratch;
use residuals::ResidualScratch;
use switch::SwitchScratch;
use taps::TapScratch;
use values::{ValueScratch, exclude_own_value};

/// Tokens per forward pass while reading a prompt. 64 read prompts up to 11
/// percent faster than 32 on x86, and 7 percent on an Allwinner A733's
/// Cortex-A76 cores, for 2 to 6 MB more scratch memory. 128 was slower again
/// on the A733.
const DEFAULT_BATCH: usize = 64;

/// The same for models with experts. A batch is split among the experts its
/// tokens are routed to, so each expert needs a larger batch for its
/// multiply to fill the prompt route's tiles. On x86, 128 read prompts 21
/// to 51 percent faster than 32 for 13 to 44 MB more scratch memory.
const DEFAULT_BATCH_EXPERTS: usize = 128;

/// With more threads than this both are twice as large. Attention shares a
/// batch out in a few pieces for each head, which are too few for more. On 20
/// threads prompts read 2 to 16 percent faster so, for 4 to 34 MB more. A
/// board has no more than 8.
const FEW_THREADS: usize = 8;

/// The same when layers run on a GPU.
pub(super) const DEFAULT_BATCH_DEVICES: usize = 512;

/// Rows of logits computed together when every token's are wanted. Each is
/// a float per vocabulary entry, half a megabyte for the larger ones.
pub(super) const LOGIT_ROWS: usize = 8;

/// Rows of a batch of steps at most: the tokens of conversations that write,
/// and the guesses after them. It has room for the largest blocks of draft
/// models, 15 guesses.
pub(super) const STEP_ROWS: usize = 16;

/// The most likely tokens of a row whose logits [`Want::Top`] may give
/// alone, the `TOP` of `top.comp`.
pub(super) const TOP_TOKENS: usize = 128;

/// Receives what is computed for each token: the token's row in the batch
/// and its floats.
pub(super) type Each<'e> = &'e mut dyn FnMut(usize, &[f32]);

/// What a batch is evaluated for.
pub(super) enum Want<'e> {
    /// What later tokens need, and nothing else.
    State,
    /// The logits after the last token.
    Last(&'e mut [f32]),
    /// The logits after every token of a batch of steps, row after row. They
    /// are what each token would get in a batch of its own, to the last bit.
    Rows(&'e mut [f32]),
    /// The same, where only the most likely tokens of each row need theirs
    /// and the others may be negative infinity: a GPU behind a slow bus
    /// sends no more (`model/device/record.rs`). The CPU computes them all.
    Top(&'e mut [f32]),
    /// The same for any number of tokens, one after the other.
    Logits(Each<'e>),
    /// The same for the tokens of some rows.
    Some(&'e [usize], Each<'e>),
    /// The final hidden state of every token, normalized.
    Hidden(Each<'e>),
}

/// One conversation's tokens in a batch.
pub(super) struct Part<'a> {
    pub(super) context: &'a mut Context,
    pub(super) tokens: &'a [u32],
    /// Rows of floats that take the place of their embeddings. Empty for
    /// tokens that have some.
    pub(super) embeddings: &'a [f32],
    /// The rows of the batch they are.
    rows: Range<usize>,
    /// Context position of the first one.
    pub(super) first_position: usize,
    /// Their rotary positions.
    rotary: Rotary<'a>,
    /// Whether they attend to each other both ways, as the rows of Gemma 3's
    /// images do. They have to be in one batch.
    pub(super) together: bool,
    /// Which of them see which, in a model that reads its prompts both ways.
    /// Its one part is all of the prompt.
    pub(super) sight: Sight<'a>,
    /// Where texts end that know nothing of each other, if the part is several
    /// of them. Empty for the tokens of one conversation.
    pub(super) texts: &'a [usize],
    /// Whether the blocks read them with their visual experts (CogVLM's
    /// image). Such a part is evaluated alone.
    pub(super) experts: bool,
    /// What their rows start from.
    start: Start<'a>,
}

/// The rotary positions of the rows of a part.
#[derive(Clone, Copy)]
pub(super) enum Rotary<'a> {
    /// One after another, from this one. That is the context position of
    /// the first, unless media before took fewer positions than rows.
    From(usize),
    /// Four numbers for each row (M-RoPE): see [`Media::axes`].
    ///
    /// [`Media::axes`]: super::media::Media
    Axes(&'a [[u32; 4]]),
}

/// What the rows of a batch start from.
#[derive(Clone, Copy)]
pub(super) enum Start<'a> {
    /// The embeddings of their tokens.
    Embeddings,
    /// Rows that a draft model made. The tokens are only counted.
    Rows(&'a [f32]),
    /// The same, and what the attention of its only block reads (EAGLE-3).
    Pairs(&'a [f32], &'a [f32]),
    /// Nothing is computed for the tokens, and every block keeps the keys and
    /// values that it makes of these rows (DFlash).
    Kept(&'a [f32]),
}

impl<'a> Part<'a> {
    /// The next `tokens` of a conversation.
    pub fn new(context: &'a mut Context, tokens: &'a [u32]) -> Part<'a> {
        let first_position = context.tokens.len();
        Part {
            // This would be below zero among the rows of an image that is near
            // the start. They are given positions of their own.
            rotary: Rotary::From(first_position.saturating_sub(context.lag())),
            first_position,
            context,
            tokens,
            embeddings: &[],
            rows: 0..0,
            together: false,
            sight: Sight::All,
            texts: &[],
            experts: false,
            start: Start::Embeddings,
        }
    }

    /// The same from something else than embeddings. Such a part makes a
    /// batch of its own.
    pub fn from(self, start: Start<'a>) -> Part<'a> {
        Part { start, ..self }
    }

    /// The same at a position that the context does not end at.
    pub fn at(self, first_position: usize) -> Part<'a> {
        Part {
            first_position,
            rotary: Rotary::From(first_position),
            ..self
        }
    }

    /// The same with `embeddings`, a row for each token that stands for one
    /// ([`is_media`]), or none.
    pub fn with(self, embeddings: &'a [f32]) -> Part<'a> {
        Part { embeddings, ..self }
    }

    /// How many of its tokens stand for a row of floats, which it may have
    /// been given.
    fn given_rows(&self) -> usize {
        match self.embeddings {
            [] => 0,
            _ => self.tokens.iter().filter(|token| is_media(**token)).count(),
        }
    }

    /// The same as all of a prompt whose rows see each other like this.
    pub fn seeing(self, sight: Sight<'a>) -> Part<'a> {
        Part { sight, ..self }
    }

    /// The same as several texts, one after the other, that know nothing of each
    /// other. They end at `texts`, and the context has nothing before them.
    pub fn of_texts(self, texts: &'a [usize]) -> Part<'a> {
        debug_assert_eq!(texts.last(), Some(&self.tokens.len()));
        debug_assert!(self.first_position == 0);
        Part { texts, ..self }
    }

    /// The same with rows of media: their rotary positions, and whether they
    /// attend to each other both ways.
    pub fn placed(self, rotary: Rotary<'a>, together: bool) -> Part<'a> {
        Part {
            rotary,
            together,
            ..self
        }
    }

    /// The same, read by the blocks' visual experts where `experts` is set.
    pub(super) fn with_experts(self, experts: bool) -> Part<'a> {
        Part { experts, ..self }
    }

    /// The rotary positions of its rows.
    pub fn rotary(&self) -> Rotary<'a> {
        self.rotary
    }

    /// The context position of a row of the batch.
    fn position(&self, row: usize) -> usize {
        self.first_position + row - self.rows.start
    }

    /// The positions of the text that has one at `position`: all of the
    /// context's, unless the part is several texts.
    fn text_at(&self, position: usize) -> Range<usize> {
        let all = self.first_position + self.rows.len();
        let before = self.texts.partition_point(|&end| end <= position);
        let start = before.checked_sub(1).map_or(0, |last| self.texts[last]);
        start..self.texts.get(before).map_or(all, |&end| end)
    }

    /// The place of a row of the batch in its text.
    fn place(&self, row: usize) -> usize {
        let position = self.position(row);
        position - self.text_at(position).start
    }

    /// Its places, when its rows see each other both ways.
    fn span(&self) -> Option<Range<usize>> {
        let places = self.first_position..self.first_position + self.rows.len();
        self.together.then_some(places)
    }
}

/// The part that a row of the batch belongs to.
fn part_of<'p, 'a>(parts: &'p [Part<'a>], row: usize) -> &'p Part<'a> {
    let last = &parts[parts.len() - 1];
    parts
        .iter()
        .find(|part| part.rows.contains(&row))
        .unwrap_or(last)
}

/// Attention over fewer multiply-adds than this runs on the calling thread.
const INLINE_ATTENTION_WORK: usize = 64 * 1024;

/// Normalizes `x` into `out`, with LayerNorm or RMS norm as the model has
/// it, and applies what was learned.
pub(super) fn normalize(
    kernels: &Kernels,
    config: &Config,
    x: &[f32],
    norm: &Norm,
    out: &mut [f32],
) {
    let eps = config.norm_eps;
    if config.layer_norm {
        standardize(x, eps, out);
        for (value, gain) in out.iter_mut().zip(&norm.gain) {
            *value *= gain;
        }
    } else if config.norm_groups > 1 {
        let width = x.len() / config.norm_groups;
        let parts = x.chunks_exact(width).zip(norm.gain.chunks_exact(width));
        for ((x, gain), out) in parts.zip(out.chunks_exact_mut(width)) {
            rms_norm(kernels, x, gain, eps, out);
        }
    } else {
        rms_norm(kernels, x, &norm.gain, eps, out);
    }
    for (value, bias) in out.iter_mut().zip(&norm.bias) {
        *value += bias;
    }
}

/// LayerNorm without its learned part: `(x - mean) / sqrt(variance + eps)`.
/// The sums are taken in double precision, as ggml takes them.
fn standardize(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let variance = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (variance + eps as f64).sqrt();
    for (out, &v) in out.iter_mut().zip(x) {
        *out = ((v as f64 - mean) * scale) as f32;
    }
}

/// RMS normalization with a learned gain: `out = x / rms(x) * weight`. No
/// weight is no gain.
fn rms_norm(kernels: &Kernels, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    if weight.is_empty() {
        out.copy_from_slice(x);
        return rms_norm_unit(kernels, out, eps);
    }
    let scale = 1.0 / (kernels.sum_squares(x) / x.len() as f32 + eps).sqrt();
    for ((out, value), gain) in out.iter_mut().zip(x).zip(weight) {
        *out = value * scale * gain;
    }
}

/// [`rms_norm`] in place, with a weight.
pub(super) fn rms_norm_in_place(kernels: &Kernels, x: &mut [f32], weight: &[f32], eps: f32) {
    let scale = 1.0 / (kernels.sum_squares(x) / x.len() as f32 + eps).sqrt();
    for (value, gain) in x.iter_mut().zip(weight) {
        *value *= scale * gain;
    }
}

/// RMS normalization without a gain, in place.
fn rms_norm_unit(kernels: &Kernels, x: &mut [f32], eps: f32) {
    let scale = 1.0 / (kernels.sum_squares(x) / x.len() as f32 + eps).sqrt();
    x.iter_mut().for_each(|value| *value *= scale);
}

/// Takes apart queries that come with a gate for every output. `rows` holds
/// each token's heads, a query and then its gate. Afterwards the queries are
/// side by side at its start, and the gates in `gates`.
fn split_gates(rows: &mut [f32], gates: &mut [f32], q_dim: usize, head_dim: usize) {
    for (token, gates) in gates.chunks_exact_mut(q_dim).enumerate() {
        for (head, gates) in gates.chunks_exact_mut(head_dim).enumerate() {
            let from = token * 2 * q_dim + head * 2 * head_dim;
            gates.copy_from_slice(&rows[from + head_dim..from + 2 * head_dim]);
            // Queries only move down, over what was taken already.
            let to = token * q_dim + head * head_dim;
            rows.copy_within(from..from + head_dim, to);
        }
    }
}

/// Reads row `row` of `matrix` as f32.
pub(super) fn read_row(map: &Mapping, matrix: &Matrix, row: usize, out: &mut [f32]) {
    matrix.read(map, row, out);
}

/// Has the drive read the rows of `table` for the tokens of a step, all of them
/// together. They are all over the table, and each would wait for its turn as
/// it is used while the drive is busy with the other weights of a new model.
fn read_rows_soon(map: &Mapping, table: &Matrix, parts: &[Part]) {
    let tokens = parts.iter().flat_map(|part| part.tokens);
    let rows = tokens.filter(|&&token| !is_media(token));
    map.read_soon(rows.map(|&token| table.place(token as usize)));
}

/// Buffers of the attention blocks, sized for a full batch.
struct AttentionScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// The attention output before its projection.
    attended: Vec<f32>,
    /// Output gates, one per head, for models that have them.
    gates: Vec<f32>,
    /// The slopes of the heads of the last layer that ran, for models whose
    /// scores have a bias by distance (ALiBi). Empty for others.
    slopes: Vec<f32>,
    /// What values are made of beside a projection.
    values: ValueScratch,
    /// Attention scores and a scaled query, one pair per thread slot.
    slots: Slots,
    /// What the blocks of a long row of shared attention give each head,
    /// when threads take them apart (`forward/rows.rs`). Empty until then.
    partials: Vec<f32>,
    /// For models with an indexer, which chooses what is attended to.
    index: IndexerScratch,
}

/// Buffers of the convolution blocks. Empty for models without them.
#[derive(Default)]
struct ConvScratch {
    /// The input gate, output gate and signal of each token.
    b: Vec<f32>,
    c: Vec<f32>,
    signal: Vec<f32>,
    /// The convolution's inputs: the saved state, then one row per token.
    history: Vec<f32>,
    /// One token's weighted sum over the kernel taps.
    sum: Vec<f32>,
}

/// Buffers of the mixture-of-experts layers. Empty for other models.
#[derive(Default)]
struct ExpertScratch {
    /// The router's scores, one row per token.
    scores: Vec<f32>,
    /// The experts that each row's token names, in layers where it does.
    named: Vec<u32>,
    /// Experts already picked for the row being routed.
    taken: Vec<bool>,
    /// Each row's experts and weights, row after row.
    chosen: Vec<(usize, f32)>,
    /// Where each expert's rows start in the grouped order, and the next
    /// free place while they are sorted there.
    starts: Vec<usize>,
    next: Vec<usize>,
    /// The grouped order: for each expert, the rows routed to it, with
    /// their weights.
    pairs: Vec<(usize, f32)>,
    /// The rows of `pairs` that each expert in use reads.
    groups: Vec<Range<usize>>,
    /// The gate, up and down maps of each expert in use.
    linears: Vec<Linear>,
    /// The expert each group belongs to.
    group_experts: Vec<usize>,
    /// One expert's bias row, read from the file.
    bias: Vec<f32>,
    /// The input of every pair, then its gate and up projections, then
    /// its output.
    inputs: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    out: Vec<f32>,
    /// The shared expert's gate, one per row.
    shared_gates: Vec<f32>,
    /// The rows in the space the experts work in, and their output out of
    /// it. Empty for models whose experts work on the hidden state. GroveMoE
    /// keeps the input of its two mixtures in the latter.
    latent: Vec<f32>,
    latent_out: Vec<f32>,
    /// What routers pass on from block to block.
    depth: DepthScratch,
}

impl ExpertScratch {
    /// Buffers for so many scores, and pairs of a row and an expert. The
    /// experts read and put out `width` floats, and are `n_ff` wide inside.
    fn new(scores: usize, pairs: usize, [width, n_ff]: [usize; 2]) -> ExpertScratch {
        ExpertScratch {
            scores: vec![0.0; scores],
            inputs: vec![0.0; pairs * width],
            gate: vec![0.0; pairs * n_ff],
            up: vec![0.0; pairs * n_ff],
            out: vec![0.0; pairs * width],
            ..ExpertScratch::default()
        }
    }
}

/// Buffers of Gemma 4's per-layer inputs. Empty for other models.
#[derive(Default)]
struct PerLayerScratch {
    /// Each token's input to every layer, side by side.
    inputs: Vec<f32>,
    /// One token's row of the per-layer embeddings.
    row: Vec<f32>,
    /// The per-layer gate of each active token.
    gate: Vec<f32>,
}

/// Buffers reused by every forward pass. Sizes are for a full batch.
struct Scratch {
    /// The hidden state, one row per token.
    x: Vec<f32>,
    /// A normalized copy of the hidden state, then block outputs.
    h: Vec<f32>,
    attention: AttentionScratch,
    conv: ConvScratch,
    mamba: MambaScratch,
    delta: DeltaScratch,
    lightning: LightningScratch,
    /// The feed-forward gate and up projections.
    gate: Vec<f32>,
    up: Vec<f32>,
    /// The normalized input of a parallel block, kept for its feed-forward
    /// network, for a Mamba block beside attention or for experts beside the
    /// network, while the other half runs. Empty for other models.
    parallel: Vec<f32>,
    /// The embeddings, for models whose blocks add them to what they put
    /// out. Empty for others.
    embedded: Vec<f32>,
    experts: ExpertScratch,
    per_layer: PerLayerScratch,
    altup: AltupScratch,
    rwkv: RwkvScratch,
    mla: MlaScratch,
    inkling: InklingScratch,
    hyper: HyperScratch,
    engram: EngramScratch,
    compress: CompressScratch,
    passes: PassScratch,
    residuals: ResidualScratch,
    taps: TapScratch,
    switch: SwitchScratch,
    cca: CcaScratch,
    metis: MetisScratch,
    acts: ActScratch,
    rope: RopeTables,
}

impl Scratch {
    /// Buffers for batches of `batch` tokens of `model`, in contexts of
    /// `n_ctx`, with a slot for attention for each of `slots` threads.
    fn new(model: &Model, batch: usize, slots: usize, n_ctx: usize, rope: RopeTables) -> Scratch {
        let c = model.config();
        let d = c.n_embd;
        let conv_scratch = if c.layers.iter().any(LayerSpec::convolves) {
            ConvScratch {
                b: vec![0.0; batch * d],
                c: vec![0.0; batch * d],
                signal: vec![0.0; batch * d],
                history: vec![0.0; (c.conv_kernel - 1 + batch) * d],
                sum: vec![0.0; d],
            }
        } else {
            ConvScratch::default()
        };
        let mamba = c
            .layers
            .iter()
            .find_map(LayerSpec::ssm)
            .map(|ssm| MambaScratch::new(&ssm, batch))
            .unwrap_or_default();
        let delta = c
            .layers
            .iter()
            .find_map(|layer| match layer.mixer {
                Mixer::DeltaNet(shape) => Some(DeltaScratch::new(&shape, batch)),
                _ => None,
            })
            .unwrap_or_default();
        let lightning = c
            .layers
            .iter()
            .find_map(|layer| match layer.mixer {
                Mixer::Lightning(shape) => Some(LightningScratch::new(&shape, batch)),
                _ => None,
            })
            .unwrap_or_default();
        let per = c.per_layer_embd;
        let per_layer = if per > 0 {
            PerLayerScratch {
                inputs: vec![0.0; batch * per * c.n_layer],
                row: vec![0.0; per * c.n_layer],
                gate: vec![0.0; batch * per],
            }
        } else {
            PerLayerScratch::default()
        };
        // Gates per head or per output, and queries that come with theirs.
        let (mut n_gates, mut n_query_rows) = (0, c.max_q_dim());
        for (layer, spec) in model.weights().layers.iter().zip(&c.layers) {
            let gates = match &layer.mixer {
                MixerWeights::Attention(weights) => {
                    n_query_rows = n_query_rows.max(weights.q.rows);
                    match &weights.gate {
                        Some(gate) => gate.rows,
                        None => weights.q.rows - spec.q_dim(),
                    }
                }
                MixerWeights::Mla(weights) => weights.gate.as_ref().map_or(0, |gate| gate.rows),
                _ => 0,
            };
            n_gates = n_gates.max(gates);
        }
        let (q_dim, kv_dim, n_ff) = (c.max_q_dim(), c.max_kv_dim(), c.max_n_ff());
        // A linear map in the place of attention reads a copy of its input.
        let n_attended = match c.layers.iter().any(|layer| layer.mixer == Mixer::Linear) {
            true => q_dim.max(d),
            false => q_dim,
        };
        let experts = match &c.routing {
            // Metis has buffers of its own.
            Some(_) if c.metis.is_some() => ExpertScratch::default(),
            Some(routing) => {
                let n_ff_expert = c
                    .layers
                    .iter()
                    .map(|layer| layer.n_ff_expert)
                    .max()
                    .unwrap_or(0);
                // The largest sizes of the layers with experts. Inkling's
                // layers are elsewhere, and all alike.
                let layers = model.weights().layers.iter().zip(&c.layers);
                let experts = layers.filter_map(|(layer, spec)| Some((layer.experts()?, spec)));
                let most = |size: fn(&Experts, &LayerSpec) -> usize, usual: usize| {
                    let sizes = experts.clone().map(|(experts, spec)| size(experts, spec));
                    sizes.max().unwrap_or(usual)
                };
                let count = most(|experts, _| experts.count(), routing.count);
                let pairs = batch * most(|_, spec| spec.experts_used, routing.used);
                // What the experts read is narrower than the hidden state
                // where they work in a space of their own.
                let width = most(|experts, _| experts.width(), d);
                let latent = most(|experts, _| experts.latent_width(), 0);
                let keeps_rows = latent > 0 || routing.chunks.is_some();
                let mut routers = experts.clone().filter_map(|(w, _)| w.depth.as_ref());
                ExpertScratch {
                    depth: routers.next().map_or(DepthScratch::default(), |router| {
                        DepthScratch::new(batch, router.norm.len(), count)
                    }),
                    shared_gates: vec![0.0; batch],
                    latent: vec![0.0; batch * latent],
                    latent_out: vec![0.0; if keeps_rows { batch * d } else { 0 }],
                    ..ExpertScratch::new(batch * count, pairs, [width, n_ff_expert])
                }
            }
            None => ExpertScratch::default(),
        };
        Scratch {
            x: vec![0.0; batch * d],
            h: vec![0.0; batch * c.draft.as_ref().map_or(d, |draft| draft.reads(d))],
            attention: AttentionScratch {
                q: vec![0.0; batch * n_query_rows],
                k: vec![0.0; batch * kv_dim],
                v: vec![0.0; batch * c.max_v_dim()],
                attended: vec![0.0; batch * n_attended.max(c.max_out_dim())],
                gates: vec![0.0; batch * n_gates],
                slopes: Vec::new(),
                values: ValueScratch::new(c, model.weights(), batch),
                slots: Slots(
                    (0..slots)
                        .map(|_| UnsafeCell::new((Vec::new(), Vec::new())))
                        .collect(),
                ),
                partials: Vec::new(),
                index: IndexerScratch::new(c.indexer_for(n_ctx)),
            },
            conv: conv_scratch,
            mamba,
            delta,
            lightning,
            gate: vec![0.0; batch * n_ff],
            // RWKV's channel mixing has no up projection.
            up: vec![
                0.0;
                if c.rwkv.is_some_and(|rwkv| !rwkv.qwen) {
                    0
                } else {
                    batch * n_ff
                }
            ],
            parallel: if c.parallel
                || c.experts_beside
                || c.layers.iter().any(|layer| layer.beside.is_some())
                || model.weights().enter_early()
            {
                vec![0.0; batch * d]
            } else {
                Vec::new()
            },
            embedded: vec![0.0; if c.embedding_skips { batch * d } else { 0 }],
            experts,
            per_layer,
            altup: match &model.weights().altup {
                Some(altup) => AltupScratch::new(altup, batch, d, per),
                None => AltupScratch::default(),
            },
            rwkv: RwkvScratch::new(c, model.weights(), batch),
            mla: MlaScratch::new(model, batch),
            inkling: InklingScratch::new(c, batch),
            hyper: HyperScratch::new(c, batch),
            engram: EngramScratch::default(),
            compress: CompressScratch::default(),
            passes: PassScratch::new(c, batch),
            residuals: ResidualScratch::default(),
            taps: TapScratch::new(c, model.weights(), batch),
            switch: SwitchScratch::new(c.switch.as_ref(), batch, d.max(q_dim).max(n_ff)),
            cca: CcaScratch::new(c, batch),
            metis: MetisScratch::new(c, batch),
            acts: ActScratch::default(),
            rope,
        }
    }
}

/// Per-thread scratch for attention.
struct Slots(Vec<UnsafeCell<(Vec<f32>, Vec<f32>)>>);

// SAFETY: the thread pool hands each slot index to one thread at a time, and
// a slot's buffers are only reached through that index.
unsafe impl Sync for Slots {}

/// What runs a model: its threads and its buffers. The sessions that share
/// one take turns.
pub(super) struct Worker {
    model: Arc<Model>,
    kernels: &'static Kernels,
    /// Threads for generating, one token at a time.
    pool: Arc<ThreadPool>,
    /// Threads for reading prompts, when their number differs.
    batch_pool: Option<Arc<ThreadPool>>,
    /// How steps of one token are the fastest, unless a GPU runs layers.
    pace: Option<Pace>,
    /// Tokens of a prompt that are evaluated together, and how many there is room for.
    batch: usize,
    most: usize,
    /// One past the last block that keeps something for later tokens: a
    /// key/value cache, a convolution state or a recurrent state. From that
    /// block on, only the rows whose output is wanted are computed in full.
    state_end: usize,
    scratch: Scratch,
    /// The logits of a batch that several sessions share, empty until there
    /// is one.
    rows: Vec<f32>,
    /// Stage timings, when profiling is on.
    profile: Option<Profile>,
    /// Runs the layers on a GPU, when they do.
    devices: Option<Devices>,
    /// The size of the contexts it runs.
    n_ctx: usize,
}

impl Worker {
    /// Makes the threads and the buffers for contexts of `n_ctx` tokens.
    pub fn new(model: Arc<Model>, config: &SessionConfig, n_ctx: usize) -> Result<Worker> {
        let c = model.config();
        let rope = RopeTables::new(c, rope_factors(&model, n_ctx));
        let shares = Devices::plan(&model, config, n_ctx, &rope)?;
        let threads = if config.threads == 0 {
            default_threads()
        } else {
            config.threads
        };
        let batch_threads = match (config.batch_threads, config.threads) {
            (0, 0) => default_batch_threads(),
            (0, _) => threads,
            (chosen, _) => chosen,
        };
        let many = batch_threads > FEW_THREADS && !config.steady;
        let more = if many { 2 } else { 1 };
        let batch = match config.batch {
            0 if !shares.is_empty() => DEFAULT_BATCH_DEVICES,
            0 if c.routing.is_some() => DEFAULT_BATCH_EXPERTS * more,
            0 => DEFAULT_BATCH * more,
            chosen => chosen,
        };
        let batch = batch.max(c.least_batch());
        if threads > 4096 || batch_threads > 4096 || batch > 1 << 16 {
            return Err(Error::invalid("thread count or batch size out of range"));
        }
        let kernels = config.kernels.unwrap_or_else(kernels::best);
        let new = |threads| Arc::new(ThreadPool::new(threads));
        let pool = new(threads);
        let batch_pool = (batch_threads != threads).then(|| new(batch_threads));

        let most = Devices::most_rows(&model, config, &shares, (n_ctx, batch), &rope);
        let scratch = Scratch::new(&model, most, threads.max(batch_threads), n_ctx, rope);
        let state_end = (0..c.n_layer)
            .rev()
            .find(|&index| Context::keeps(c, index))
            .map_or(0, |index| index + 1);
        let (rows, rope) = ((batch, most), &scratch.rope);
        let devices = Devices::open(&model, &shares, rows, rope, state_end, config.cache)?;
        let most = devices.as_ref().map_or(batch, Devices::rows);
        // A GPU that runs layers takes its own time.
        let timed = devices.is_none();
        Ok(Worker {
            model,
            kernels,
            pace: timed.then(|| Pace::new(pool.threads(), config.threads == 0)),
            pool,
            batch_pool,
            batch,
            most,
            state_end,
            scratch,
            rows: Vec::new(),
            profile: None,
            devices,
            n_ctx,
        })
    }

    /// Runs on the threads of `other` from here on, if they are as many. A
    /// model and its draft model take turns, and the idle threads of one would
    /// be in the way of the other's for a moment each time.
    pub fn share_threads(&mut self, other: &Worker) {
        let own = (self.threads(), self.batch_threads());
        if own == (other.threads(), other.batch_threads()) {
            self.pool = Arc::clone(&other.pool);
            self.batch_pool = other.batch_pool.clone();
        }
    }

    /// Makes room for batches of `rows` tokens. Media whose rows attend to
    /// each other both ways has to be read in one batch. Returns false where
    /// layers run on GPUs, whose buffers are made for the batch they have, and
    /// for a smaller one where its hidden state is wanted (`shown`).
    pub fn fit(&mut self, rows: usize, shown: bool) -> bool {
        if rows <= if shown { self.batch } else { self.most } {
            return true;
        }
        if self.devices.is_some() {
            return false;
        }
        let slots = self.threads().max(self.batch_threads());
        let rope = std::mem::take(&mut self.scratch.rope);
        let acts = std::mem::take(&mut self.scratch.acts);
        self.scratch = Scratch::new(&self.model, rows, slots, self.n_ctx, rope);
        self.scratch.acts = acts;
        (self.batch, self.most) = (rows, rows);
        true
    }

    /// The GPUs that run the last layers, if there are any.
    pub fn devices(&self) -> Option<&Devices> {
        self.devices.as_ref()
    }

    /// A buffer for the logits of several sessions.
    pub fn rows(&mut self) -> &mut Vec<f32> {
        &mut self.rows
    }

    /// The kernels this computes with.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// Tokens of a prompt that are evaluated together while others wait.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Tokens evaluated together at most.
    pub fn most(&self) -> usize {
        self.most
    }

    /// Threads that generate, at most.
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// How many of them do, as far as is known which number is the fastest.
    pub fn active_threads(&self) -> usize {
        match &self.pace {
            Some(pace) => pace.chosen().threads,
            None => self.threads(),
        }
    }

    /// Threads that read prompts.
    pub fn batch_threads(&self) -> usize {
        self.batch_pool.as_ref().unwrap_or(&self.pool).threads()
    }

    /// How positions are rotated.
    pub fn rope(&self) -> &RopeTables {
        &self.scratch.rope
    }

    /// Rows of a batch of steps at most.
    pub fn step_rows(&self) -> usize {
        // GPUs have a kernel for a few rows, and more take the prompts'.
        let most = match self.devices {
            Some(_) => TILE_BATCH - 1,
            None => STEP_ROWS,
        };
        self.batch.min(most)
    }

    /// Whether the tokens of several conversations can run as one batch.
    pub fn batches_parts(&self) -> bool {
        // RWKV's and Inkling's blocks run one conversation at a time.
        self.model.weights().inkling.is_none() && self.model.config().rwkv.is_none()
    }

    /// Whether layers are computed for all tokens of a batch that would
    /// otherwise be computed for those whose output is wanted, because of what
    /// a context gives. Only for a context that nothing is in but a cache,
    /// which can go back.
    pub fn computes_more_for(&self, context: &Context) -> bool {
        let depth = context.given.as_ref().map_or(0, |given| given.depth());
        depth > self.state_end && context.recurrent.is_empty() && context.conv.rows() == 0
    }

    /// Starts or stops timing the stages of every forward pass. Starting
    /// resets the timings.
    pub fn set_profiling(&mut self, on: bool) {
        self.profile = on.then(Profile::new);
        self.scratch.acts.set_timing(on);
    }

    /// Has what goes into each weight matrix added up from now on, or no longer.
    /// Returns what there was until now.
    pub fn add_up_inputs(&mut self, on: bool) -> Option<Box<Inputs>> {
        let inputs = on.then(Box::default);
        std::mem::replace(&mut self.scratch.acts.inputs, inputs)
    }

    /// The stage timings gathered since profiling was turned on.
    pub fn profile(&self) -> Option<Profile> {
        let mut profile = self.profile.clone()?;
        profile.quantize = self.scratch.acts.quantize_time();
        Some(profile)
    }

    /// Multiplies the rows of `x` by `linear`, a map of `model`, whose
    /// adapters have these `scales`.
    pub fn apply(&mut self, model: &Model, scales: &[f32], linear: &Linear, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / linear.matrix.cols;
        let mut out = vec![0.0; rows * linear.rows];
        let (engine, acts) = self.engine_for(model, scales, rows);
        let mut targets = [Target::new(linear, &mut out)];
        engine.multiply(acts, x, linear.matrix.cols, &mut targets);
        out
    }

    /// The same with some rows of the map, those of `ranges`. For each row of
    /// `x` there is what one range after another makes of it.
    pub fn apply_parts(
        &mut self,
        model: &Model,
        scales: &[f32],
        linear: &Linear,
        ranges: &[Range<usize>],
        x: &[f32],
    ) -> Vec<f32> {
        let rows = x.len() / linear.matrix.cols;
        let each: usize = ranges.iter().map(ExactSizeIterator::len).sum();
        let mut out = vec![0.0; rows * each];
        let (engine, acts) = self.engine_for(model, scales, rows);
        multiply_parts(&engine, acts, linear, ranges, x, &mut out);
        out
    }

    /// What the blocks of `stack`, which are in the file of the model, make of
    /// `rows`.
    pub fn read_stack(&mut self, stack: &Stack, rows: &[f32]) -> Vec<f32> {
        let pool = self.batch_pool.as_ref().unwrap_or(&self.pool);
        stack.read(self.kernels, pool, self.model.gguf().mapping(), rows)
    }

    /// What multiplies `rows` rows by weights of `model`. A few rows are
    /// arithmetic and get every core. One waits on memory and gets the fast
    /// ones, as in the forward pass.
    fn engine_for<'w>(
        &'w mut self,
        model: &'w Model,
        scales: &'w [f32],
        rows: usize,
    ) -> (Engine<'w>, &'w mut ActScratch) {
        let engine = Engine {
            kernels: self.kernels,
            pool: match &self.batch_pool {
                Some(batch_pool) if rows > 1 => batch_pool,
                _ => &self.pool,
            },
            map: model.gguf().mapping(),
            adapters: model.adapters(),
            scales,
            tiles: true,
        };
        (engine, &mut self.scratch.acts)
    }

    /// Writes the logits of rows of the final hidden state to `out`, with
    /// adapters of these `scales`.
    pub fn logits(&mut self, scales: &[f32], hidden: &[f32], out: &mut [f32]) {
        let (model, acts) = (&self.model, &mut self.scratch.acts);
        let engine = Engine {
            kernels: self.kernels,
            pool: &self.pool,
            map: model.gguf().mapping(),
            adapters: model.adapters(),
            scales,
            tiles: true,
        };
        score(&engine, acts, model.config(), model.weights(), hidden, out);
    }

    /// Writes the logits of the tokens of `ranges` alone to `out`: for each
    /// row of the final hidden state, one range after another. Only their
    /// rows of the output matrix are read, where that has a row for each
    /// token.
    pub fn logits_among(
        &mut self,
        scales: &[f32],
        hidden: &[f32],
        ranges: &[Range<usize>],
        out: &mut [f32],
    ) {
        let (model, acts) = (&self.model, &mut self.scratch.acts);
        let engine = Engine {
            kernels: self.kernels,
            pool: &self.pool,
            map: model.gguf().mapping(),
            adapters: model.adapters(),
            scales,
            tiles: true,
        };
        let (config, weights) = (model.config(), model.weights());
        let rows = hidden.len() / config.n_embd;
        if weights.output.rows < config.n_vocab || !config.masked_tokens.is_empty() {
            let mut all = vec![0.0; rows * config.n_vocab];
            score(&engine, acts, config, weights, hidden, &mut all);
            let picked = all
                .chunks_exact(config.n_vocab)
                .flat_map(|all| ranges.iter().flat_map(|range| &all[range.clone()]));
            out.iter_mut().zip(picked).for_each(|(o, p)| *o = *p);
            return;
        }
        multiply_parts(&engine, acts, &weights.output, ranges, hidden, out);
        soften(&engine, config, out);
    }

    /// Runs one batch through the model, the next tokens of one conversation
    /// or of several, and adds them to their contexts. Only a batch of one
    /// part may want the output of fewer than all of its rows. All of its
    /// rows have adapters of the same scales, those of the first one.
    pub fn forward(&mut self, parts: &mut [Part<'_>], want: Want<'_>) {
        // Only one token waits for memory so long that fewer threads can be
        // faster.
        let rows: usize = parts.iter().map(|part| part.tokens.len()).sum();
        let Some(pace) = self.pace.as_ref().filter(|_| rows == 1) else {
            return self.compute(parts, want);
        };
        // A step without logits takes less, so it says nothing about others.
        let timed = matches!(want, Want::Last(_) | Want::Rows(_) | Want::Top(_));
        let way = if timed { pace.next() } else { pace.chosen() };
        self.pool.share(way.threads, way.pieces);
        let start = Instant::now();
        self.compute(parts, want);
        let took = start.elapsed();
        self.pool.share(usize::MAX, false);
        if let Some(pace) = self.pace.as_mut().filter(|_| timed) {
            pace.took(took);
        }
    }

    /// Runs a batch, on the threads that its pool has for it.
    fn compute(&mut self, parts: &mut [Part<'_>], want: Want<'_>) {
        let Worker {
            model,
            kernels,
            pool,
            batch_pool,
            state_end,
            scratch,
            profile,
            devices,
            ..
        } = self;
        let mut count = 0;
        for part in parts.iter_mut() {
            part.rows = count..count + part.tokens.len();
            count = part.rows.end;
        }
        if let Some(profile) = profile {
            profile.last = Instant::now();
        }
        let kernels: &'static Kernels = kernels;
        let model: &Model = model;
        // A batch of tokens is arithmetic and gets every core. One token
        // waits on memory and gets the fast ones.
        let pool: &ThreadPool = match batch_pool {
            Some(batch_pool) if count > 1 => batch_pool,
            _ => pool,
        };
        let (config, weights) = (model.config(), model.weights());
        let map = model.gguf().mapping();
        let adapters = model.adapters();
        let scales = Arc::clone(parts[0].context.applied.at(parts[0].first_position));
        let Scratch {
            x,
            h,
            attention,
            conv: conv_scratch,
            mamba,
            delta,
            lightning,
            gate,
            up,
            parallel,
            embedded,
            experts,
            per_layer,
            altup: altup_scratch,
            rwkv: rwkv_scratch,
            mla: mla_scratch,
            inkling: inkling_scratch,
            hyper: hyper_scratch,
            engram: engram_scratch,
            compress: compress_scratch,
            passes: pass_scratch,
            residuals: residual_scratch,
            taps: tap_scratch,
            switch,
            cca,
            metis: metis_scratch,
            acts,
            rope,
        } = scratch;

        // The rows whose output is wanted are the last ones of the batch.
        let wanted = match want {
            Want::Rows(_) | Want::Top(_) | Want::Logits(_) | Want::Some(..) | Want::Hidden(_) => {
                0..count
            }
            Want::Last(_) => count - 1..count,
            Want::State => count..count,
        };
        let (d, eps) = (config.n_embd, config.norm_eps);
        let post_eps = config.post_eps();

        // Token embeddings start the hidden state, unless a GPU makes them, or what takes their place:
        // rows of floats, or what a draft model made of its target's. A GPU
        // makes none where rows of floats take the place of some.
        let given = parts.iter().any(|part| !part.embeddings.is_empty());
        let embeds = match parts[0].start {
            Start::Embeddings => given || !devices.as_ref().is_some_and(Devices::embeds),
            Start::Kept(_) => false,
            Start::Rows(rows) | Start::Pairs(rows, _) => {
                x[..rows.len()].copy_from_slice(rows);
                false
            }
        };
        if embeds {
            read_rows_soon(map, &weights.token_embd, parts);
        }
        let inputs = weights.per_layer_inputs.as_ref();
        if let Some(table) = inputs.and_then(|inputs| inputs.token_embd.as_ref()) {
            read_rows_soon(map, table, parts);
        }
        let start = parts[0].start;
        let mut rows = x.chunks_exact_mut(d);
        for part in parts.iter().take_while(|_| embeds) {
            // The rows of floats are those of the tokens that stand for one. A
            // prompt that is read whole has text among its media. A row of
            // media may hold more than the embedding, after it.
            let width = part.embeddings.len() / part.given_rows().max(1);
            let mut embeddings = part.embeddings.chunks_exact(width.max(1));
            for (&token, row) in part.tokens.iter().zip(&mut rows) {
                let mut scale = config.embedding_scale;
                let given = is_media(token).then(|| embeddings.next()).flatten();
                if let Some(embedding) = given {
                    row.copy_from_slice(&embedding[..d]);
                    scale = if config.scales_tokens { 1.0 } else { scale };
                } else {
                    // Control tokens of a model with adapters are embedded as
                    // others.
                    let switched = config.switch.as_ref().and_then(|switch| switch.find(token));
                    let token = switched.map_or(token, |(_, embedded)| embedded);
                    read_row(map, &weights.token_embd, token as usize, row);
                    adapters.embed(kernels, &scales, token as usize, row);
                }
                if scale != 1.0 {
                    row.iter_mut().for_each(|value| *value *= scale);
                }
                if let Some((weight, bias)) = &weights.embd_norm {
                    match config.layer_norm || config.rwkv.is_some() {
                        true => rwkv::layer_norm(row, weight, bias, eps),
                        false => rms_norm_in_place(kernels, row, weight, eps),
                    }
                }
                if config.unit_embeddings {
                    rms_norm_unit(kernels, row, eps);
                }
                if let Some((shift, scale)) = &weights.extras.embd_scale {
                    for (value, (shift, scale)) in row.iter_mut().zip(shift.iter().zip(scale)) {
                        *value = (*value + shift) * scale;
                    }
                }
            }
        }
        if config.embedding_skips {
            embedded[..count * d].copy_from_slice(&x[..count * d]);
        }
        if let Some(positions) = &weights.positions {
            let own = &mut h[..d];
            for (index, row) in x.chunks_exact_mut(d).take(count).enumerate() {
                let place = part_of(parts, index).place(index);
                read_row(map, positions, place, own);
                for (value, learned) in row.iter_mut().zip(own.iter()) {
                    *value += learned;
                }
            }
        }
        rope.clear();
        let mut state_end = *state_end;
        for part in parts.iter_mut() {
            match part.rotary {
                // Each text begins at the first position anew.
                Rotary::From(_) if !part.texts.is_empty() => {
                    let mut start = 0;
                    for &end in part.texts {
                        rope.fill(0, end - start);
                        start = end;
                    }
                }
                Rotary::From(first) => rope.fill(first, part.rows.len()),
                Rotary::Axes(axes) => rope.fill_axes(&axes[..part.rows.len()]),
            }
            let end = part.first_position + part.rows.len();
            part.context.kv.reserve(end);
            // The tokens after the first are guesses, and it is one itself in
            // the eyes of a state, which takes in all of a batch or none.
            let guesses = matches!(want, Want::Rows(_)) && part.rows.len() > 1;
            let guessed = if guesses { part.rows.len() } else { 0 };
            part.context.recurrent.begin(guessed);
            if let Some(given) = &mut part.context.given {
                // Hidden states that are given of all tokens have to be
                // computed for all.
                state_end = state_end.max(given.depth());
                let rows = match given.all {
                    true => part.rows.len(),
                    false => part.rows.len().min(wanted.len()),
                };
                given.begin(end - rows..end);
            }
        }
        let mut pass = Pass {
            engine: Engine {
                kernels,
                pool,
                map,
                adapters,
                scales: &scales,
                tiles: !matches!(want, Want::Rows(_) | Want::Top(_)),
            },
            config,
            weights,
            rope,
            parts,
            acts,
            profile,
            count,
            first: 0,
            switch: config.switch.is_some().then_some(switch),
        };
        pass.start_switch();
        // A GPU that runs the first layer makes the inputs that layers have
        // of their own from the embeddings, and is given each row's own
        // embeddings for them. Otherwise they are made here.
        let first_there = devices.as_ref().is_some_and(|d| d.first_layer() == 0);
        if let Some(inputs) = &weights.per_layer_inputs {
            match first_there {
                true => pass.per_layer_rows(inputs, per_layer),
                false => pass.per_layer_inputs(inputs, &x[..count * d], per_layer),
            }
        }
        pass.start_passes(&mut x[..count * d], pass_scratch);
        pass.start_values(&x[..count * d], &mut attention.values);
        pass.lap(Phase::Embed);
        // Inkling's blocks take a path of their own. Its `layers` is empty,
        // so the loop below does nothing for it.
        if let Some(inkling) = &weights.inkling {
            let mut buffers = Buffers {
                attention: &mut *attention,
                experts: &mut *experts,
                inkling: inkling_scratch,
            };
            pass.inkling(inkling, x, &mut buffers, wanted.clone());
        }
        // So do Metis' blocks.
        if let Some(metis) = weights.extras.metis.as_deref() {
            let buffers = metis::Buffers {
                h: &mut *h,
                attention: &mut *attention,
                mamba: &mut *mamba,
                gate: &mut *gate,
                up: &mut *up,
                metis: metis_scratch,
            };
            pass.metis(metis, x, buffers, wanted.clone());
        }

        // So do Gemma 3n's, which are kept in the usual place.
        // The last layers may be on GPUs.
        let here = devices
            .as_ref()
            .map_or(weights.layers.len(), Devices::first_layer);
        let mut blocks = &weights.layers[..here];
        // A GPU runs all of them or none.
        if let Some(altup) = weights.altup.as_ref().filter(|_| here > 0) {
            blocks = &[];
            let buffers = altup::Buffers {
                h: &mut *h,
                attention: &mut *attention,
                gate: &mut *gate,
                up: &mut *up,
                per_layer: &*per_layer,
            };
            let rows = wanted.clone();
            pass.altup(altup, x, altup_scratch, buffers, state_end, rows);
        }
        // Kimi K3's blocks read streams that earlier ones kept aside.
        let residuals = weights.extras.residuals.as_ref();
        // Models with hyper-connections keep their residual streams apart.
        // `x` then holds what each half of a block reads.
        let hyper = weights.extras.hyper.as_ref();
        if hyper.is_some() {
            pass.hyper_start(x, hyper_scratch);
        }
        // DFlash 2 has convolutions over the batch around what blocks do.
        let smears = weights.extras.draft.as_deref();
        let smears = smears.map_or(&[][..], |draft| &draft.smears);
        // An image of CogVLM's goes through the blocks' visual experts. It is
        // evaluated alone.
        let visual = pass.parts.iter().any(|part| part.experts);
        for (index, (layer, spec)) in blocks.iter().zip(&config.layers).enumerate() {
            let visual_experts = layer.visual.as_deref().filter(|_| visual);
            pass.give(index, x);
            if let (Start::Kept(rows), MixerWeights::Attention(weights)) = (start, &layer.mixer) {
                h[..rows.len()].copy_from_slice(rows);
                let run = LayerRun {
                    index,
                    spec,
                    inputs: 0..count,
                    active: 0..0,
                };
                pass.attention(&run, weights, h, attention);
                continue;
            }
            // Before the last block that keeps state, every row matters.
            // From it on, only the rows whose logits are wanted do, though
            // that block still stores its state for every token.
            let active = if index + 1 < state_end {
                0..count
            } else {
                wanted.clone()
            };
            let inputs = if Context::keeps(config, index) {
                0..count
            } else {
                active.clone()
            };
            if inputs.is_empty() {
                continue;
            }
            let run = LayerRun {
                index,
                spec,
                inputs,
                active,
            };
            // RWKV blocks take a path of their own.
            if let FeedForward::ChannelMix(_) = &layer.ffn {
                let rows = run.active.start * d..run.active.end * d;
                pass.rwkv_block(&run, layer, x, h, rwkv_scratch, gate);
                pass.steer(index, &mut x[rows]);
                continue;
            }

            let n_active = run.active.len();
            if let Some(hyper) = hyper {
                let (site, rows) = (&hyper.layers[index].0, run.inputs.clone());
                pass.engram(index, rows.clone(), hyper_scratch, engram_scratch);
                let x = &mut x[rows.start * d..];
                pass.hyper_read(site, rows, x, hyper_scratch);
            }
            // What reads the block's input as it is before attention: an
            // early router, and experts beside the network.
            if let Some(weights) = layer.experts() {
                let rows = run.active.start * d..run.active.end * d;
                if weights.enters_early() {
                    let out = &mut parallel[..n_active * d];
                    match hyper.and_then(|hyper| hyper.early[index].as_deref()) {
                        Some(read) => pass.hyper_sum(read, run.active.clone(), out, hyper_scratch),
                        None => out.copy_from_slice(&x[rows.clone()]),
                    }
                    pass.enter_early(weights, out, experts);
                } else {
                    pass.route_early(weights, &x[rows.clone()], experts);
                }
                if let Some(beside) = &layer.experts_beside {
                    let out = &mut parallel[..n_active * d];
                    normalize_rows(kernels, pool, config, &x[rows], &beside.0, out);
                }
            }
            if !matches!(layer.mixer, MixerWeights::None) {
                // The mixer: attention or a convolution over positions. A
                // block that mixes the inputs of earlier ones reads that.
                let rows = run.inputs.start * d..run.inputs.end * d;
                let mixed = match residuals {
                    Some(w) => Some(pass.read_half(&run, 0, w, x, residual_scratch)),
                    None => pass.tap(&run, layer, x, tap_scratch),
                };
                let source = match mixed {
                    Some(mixed) => &mixed[rows.clone()],
                    None => &x[rows.clone()],
                };
                match (&layer.attn_norm, start) {
                    (_, Start::Pairs(_, pairs)) => h[..pairs.len()].copy_from_slice(pairs),
                    (Some(norm), _) => {
                        normalize_rows(kernels, pool, config, source, norm, &mut h[rows])
                    }
                    (None, _) => h[rows].copy_from_slice(source),
                }
                // Side by side with the mixer, the feed-forward network
                // reads the same, or the block's input behind a norm of its
                // own. A second mixer reads the same.
                if config.parallel {
                    let rows = run.active.start * d..run.active.end * d;
                    let out = &mut parallel[..n_active * d];
                    match &layer.ffn_norm {
                        Some(norm) => normalize_rows(kernels, pool, config, &x[rows], norm, out),
                        None => out.copy_from_slice(&h[rows]),
                    }
                } else if layer.beside.is_some() {
                    let rows = run.inputs.start * d..run.inputs.end * d;
                    parallel[rows.clone()].copy_from_slice(&h[rows]);
                }
                // The mixer's output may join its input as it is now.
                if let Some(scale) = config.norm_residual {
                    let rows = run.active.start * d..run.active.end * d;
                    for (x, h) in x[rows.clone()].iter_mut().zip(&h[rows]) {
                        *x = h * scale;
                    }
                }
                let around = smears.get(index).map(|[around, _]| around);
                let added = around.map(|smear| pass.smear(smear, &mut h[..count * d]));
                pass.lap(Phase::Norm);
                match &layer.mixer {
                    MixerWeights::Attention(weights) => {
                        let weights = visual_experts.map_or(weights, |own| &own.attention);
                        pass.attention(&run, weights, h, attention)
                    }
                    MixerWeights::Linear(map) => pass.linear(&run, map, h, attention),
                    MixerWeights::ShortConv(weights) => {
                        pass.short_conv(&run, weights, h, conv_scratch)
                    }
                    MixerWeights::Mamba(weights) => pass.mamba(&run, weights, h, mamba),
                    MixerWeights::Delta(weights) => pass.delta_net(&run, weights, h, delta),
                    MixerWeights::Lightning(weights) => pass.lightning(&run, weights, h, lightning),
                    MixerWeights::Rwkv(weights) => pass.time_mix(&run, weights, h, rwkv_scratch),
                    MixerWeights::None => unreachable!("checked above"),
                    MixerWeights::Mla(weights) => {
                        pass.latent_attention(&run, weights, h, attention, mla_scratch)
                    }
                    MixerWeights::Compress(weights) => {
                        pass.compressed_attention(&run, weights, h, attention, compress_scratch)
                    }
                    MixerWeights::Cca(weights) => pass.cca(&run, weights, h, attention, cca),
                }
                if let Some((smear, added)) = around.zip(added) {
                    smear.apply(&added, true, &mut h[..n_active * d]);
                }
                match &layer.beside {
                    None => {}
                    Some(BesideWeights::Mamba(weights)) => {
                        pass.mamba(&run, weights, parallel, mamba);
                        for (value, other) in h[..n_active * d].iter_mut().zip(parallel.iter()) {
                            *value += other;
                        }
                    }
                    Some(BesideWeights::ShortConv(both)) => {
                        let (weights, share) = &**both;
                        pass.short_conv(&run, weights, parallel, conv_scratch);
                        let rows = h[..n_active * d].chunks_exact_mut(d);
                        for (row, others) in rows.zip(parallel.chunks_exact(d)) {
                            for ((value, other), share) in row.iter_mut().zip(others).zip(share) {
                                *value = other + (*value - other) * share;
                            }
                        }
                    }
                }
            }
            if n_active == 0 {
                continue;
            }
            let x_active = &mut x[run.active.start * d..run.active.end * d];
            let h_active = &mut h[..n_active * d];
            if let Some(hyper) = hyper {
                let post_norm = layer.attn_post_norm.as_deref();
                let rows = (&mut *x_active, &mut *h_active);
                pass.hyper_between(&run, hyper, rows, post_norm, hyper_scratch);
            } else if !matches!(layer.mixer, MixerWeights::None) {
                let post_norm = layer.attn_post_norm.as_deref();
                match &layer.joins {
                    Some(joins) => pass.join(&joins.attn, x_active, h_active, post_norm),
                    None => add_residual(
                        (kernels, pool),
                        x_active,
                        h_active,
                        post_norm,
                        d,
                        post_eps,
                        config.residual_scale,
                    ),
                }
            }
            // A decoder with an encoder attends to what that made.
            if let Some(cross) = &weights.extras.cross {
                pass.cross_attention(&run, &cross.blocks[index], x_active, h_active, attention);
            }
            // Mamba blocks are their mixer alone. A block that is nothing at
            // all (DeciLM) is not steered either, as in llama.cpp.
            if let FeedForward::None = layer.ffn {
                if !matches!(layer.mixer, MixerWeights::None) && hyper.is_none() {
                    pass.steer(index, x_active);
                }
                pass.lap(Phase::Norm);
                continue;
            }

            // Feed-forward: a network, or a mixture of them.
            let rows = run.active.start * d..run.active.end * d;
            let source = match residuals {
                Some(w) => &pass.read_half(&run, 1, w, x, residual_scratch)[rows.clone()],
                None => &x[rows.clone()],
            };
            match &layer.ffn_norm {
                _ if config.parallel => h_active.copy_from_slice(&parallel[..n_active * d]),
                Some(norm) => normalize_rows(kernels, pool, config, source, norm, h_active),
                None => h_active.copy_from_slice(source),
            }
            let x_active = &mut x[rows];
            if let Some(scale) = config.norm_residual {
                for (x, h) in x_active.iter_mut().zip(h_active.iter()) {
                    *x = h * scale;
                }
            }
            let around = smears.get(index).map(|[_, around]| around);
            let added = around.map(|smear| pass.smear(smear, h_active));
            pass.lap(Phase::Norm);
            pass.first = run.active.start;
            match &layer.ffn {
                FeedForward::Dense(dense) => {
                    let dense = visual_experts.map_or(&**dense, |own| &own.ffn);
                    pass.dense(dense, spec, h_active, gate, up)
                }
                FeedForward::Experts(weights) => {
                    pass.name_experts(weights, run.active.clone(), experts);
                    pass.experts(weights, spec, h_active, (gate, up), experts)
                }
                FeedForward::None => unreachable!("Mamba blocks skip the feed-forward network"),
                FeedForward::ChannelMix(_) => unreachable!("RWKV blocks took their own path"),
            }
            if let Some((smear, added)) = around.zip(added) {
                smear.apply(&added, true, h_active);
            }
            let post_norm = layer.ffn_post_norm.as_deref();
            if let Some(hyper) = hyper {
                pass.hyper_after(&run, hyper, h_active, post_norm, hyper_scratch);
                continue;
            }
            match &layer.joins {
                Some(joins) => pass.join(&joins.ffn, x_active, h_active, post_norm),
                None => add_residual(
                    (kernels, pool),
                    x_active,
                    h_active,
                    post_norm,
                    d,
                    post_eps,
                    config.residual_scale,
                ),
            }
            if let Some(beside) = &layer.experts_beside {
                let rows = &mut parallel[..n_active * d];
                pass.experts(&beside.1, spec, rows, (gate, up), experts);
                add_residual((kernels, pool), x_active, rows, None, d, eps, 1.0);
            }

            if let Some(weights) = &layer.per_layer {
                pass.per_layer_update(&run, weights, x_active, h_active, per_layer);
            }
            match layer.output_scale {
                Some(scale) if config.embedding_skips => {
                    let rows = run.active.start * d..run.active.end * d;
                    kernels.axpy(scale, &embedded[rows], x_active);
                }
                Some(scale) => x_active.iter_mut().for_each(|value| *value *= scale),
                None => {}
            }
            pass.steer(index, x_active);
            pass.deepstack(index, run.active.start, x_active);
            pass.end_pass(index, x_active, h, pass_scratch);
            pass.lap(Phase::Norm);
        }
        if let Some(devices) = devices {
            // Memory was reserved before. What is left to go wrong is that
            // the GPU stops working, after which there is nothing to do.
            let inputs = match weights.per_layer_inputs {
                Some(_) => &per_layer.inputs[..count * config.per_layer_embd * config.n_layer],
                None => &[],
            };
            let rows = (&mut x[..count * d], given, inputs);
            let ran = devices.forward(pass.parts, rows, pass.rope, want);
            ran.unwrap_or_else(|error| panic!("{error}"));
            for part in pass.parts.iter_mut() {
                part.context.advance(part.tokens);
            }
            return;
        }
        if let Some(hyper) = hyper {
            // A prediction block reads every token's hidden state.
            let rows = match pass.gives_last() {
                true => 0..count,
                false => wanted.clone(),
            };
            pass.hyper_end(hyper, rows, x, hyper_scratch);
        }
        pass.give(config.n_layer, x);
        if let Some(w) = residuals {
            let at = wanted.start * d..wanted.end * d;
            let x = &mut x[at.clone()];
            let read = pass.read_depth(&w.output, wanted.clone(), x, residual_scratch);
            x.copy_from_slice(&read[at]);
        }
        for part in pass.parts.iter_mut() {
            part.context.advance(part.tokens);
        }

        let n_vocab = config.n_vocab;
        match want {
            Want::State => {}
            Want::Last(out) => pass.logits(x, h, wanted, out),
            Want::Rows(out) | Want::Top(out) => {
                pass.logits(x, h, wanted, &mut out[..count * n_vocab])
            }
            Want::Hidden(each) => {
                for (row, hidden) in x.chunks_exact(d).take(count).enumerate() {
                    let out = &mut h[..d];
                    pass.normalize_output(hidden, out);
                    each(row, out);
                }
            }
            Want::Some(rows, each) => {
                let mut scores = vec![0.0; rows.len().min(LOGIT_ROWS) * n_vocab];
                for rows in rows.chunks(LOGIT_ROWS) {
                    let out = &mut scores[..rows.len() * n_vocab];
                    pass.logits(x, h, rows.iter().copied(), out);
                    for (&row, scores) in rows.iter().zip(out.chunks_exact(n_vocab)) {
                        each(row, scores);
                    }
                }
            }
            Want::Logits(each) => {
                let mut scores = vec![0.0; count.min(LOGIT_ROWS) * n_vocab];
                for start in wanted.step_by(LOGIT_ROWS) {
                    let rows = start..(start + LOGIT_ROWS).min(count);
                    let out = &mut scores[..rows.len() * n_vocab];
                    pass.logits(x, h, rows.clone(), out);
                    for (row, scores) in rows.zip(out.chunks_exact(n_vocab)) {
                        each(row, scores);
                    }
                }
            }
        }
    }
}

/// Multiplies the rows of `x` by some rows of a map, those of `ranges`. `out`
/// gets for each row of `x` what one range after another makes of it.
fn multiply_parts(
    engine: &Engine<'_>,
    acts: &mut ActScratch,
    linear: &Linear,
    ranges: &[Range<usize>],
    x: &[f32],
    out: &mut [f32],
) {
    let cols = linear.matrix.cols;
    // An empty range has no rows to multiply by.
    let parts = ranges.iter().filter(|range| !range.is_empty());
    let parts: Vec<Linear> = parts
        .map(|range| linear.part(range.start, range.len()))
        .collect();
    // The products of a range are side by side, so those of a single row are
    // where they belong.
    let rows = x.len() / cols;
    let mut products = vec![0.0; if rows > 1 { out.len() } else { 0 }];
    let mut rest = if rows > 1 {
        &mut products[..]
    } else {
        &mut *out
    };
    let mut targets = Vec::with_capacity(parts.len());
    for part in &parts {
        let (own, after) = rest.split_at_mut(rows * part.rows);
        targets.push(Target::new(part, own));
        rest = after;
    }
    engine.multiply(acts, x, cols, &mut targets);
    if rows > 1 {
        let each = out.len() / rows;
        let mut before = 0;
        for part in &parts {
            let own = &products[rows * before..][..rows * part.rows];
            for (out, own) in out.chunks_exact_mut(each).zip(own.chunks_exact(part.rows)) {
                out[before..before + part.rows].copy_from_slice(own);
            }
            before += part.rows;
        }
    }
}

/// Writes the logits of rows of the hidden state, normalized as the output
/// matrix reads them, to `out`.
fn score(
    engine: &Engine<'_>,
    acts: &mut ActScratch,
    config: &Config,
    weights: &Weights,
    hidden: &[f32],
    out: &mut [f32],
) {
    let (d, n_vocab, scored) = (config.n_embd, config.n_vocab, weights.output.rows);
    let rows = hidden.len() / d;
    let scores = &mut out[..rows * scored];
    let mut targets = [Target::new(&weights.output, &mut *scores)];
    engine.multiply(acts, hidden, d, &mut targets);
    if scored < n_vocab {
        // Rows of a part of the vocabulary move to where that is, from the
        // last one on, so that none is written over before it moves.
        let masked = &config.masked_tokens;
        let first = if masked.start == 0 { masked.end } else { 0 };
        for row in (0..rows).rev() {
            out.copy_within(row * scored..(row + 1) * scored, row * n_vocab + first);
        }
    }
    soften(engine, config, out);
    if !config.masked_tokens.is_empty() {
        for row in out.chunks_exact_mut(n_vocab) {
            row[config.masked_tokens.clone()].fill(f32::NEG_INFINITY);
        }
    }
}

/// What some models do to their logits after the output matrix: scale them,
/// or press them into a range.
fn soften(engine: &Engine<'_>, config: &Config, out: &mut [f32]) {
    let (scale, cap) = (1.0 / config.logit_scale, config.logit_softcap);
    if scale != 1.0 || cap > 0.0 || config.logit_sigmoid.is_some() {
        // A vocabulary of 262,144 is worth the threads' while.
        let len = out.len();
        let logits = SharedOutput(out.as_mut_ptr());
        engine.pool.ranges(len, 16 * 1024, &|range| {
            // SAFETY: the ranges are disjoint and lie inside `out`.
            let logits = unsafe { logits.slice(range.start, range.len()) };
            if scale != 1.0 {
                logits.iter_mut().for_each(|logit| *logit *= scale);
            }
            if cap > 0.0 {
                let soft = |logit: f32| cap * tanh_approx(logit / cap);
                logits.iter_mut().for_each(|logit| *logit = soft(*logit));
            }
            if let Some([scale, shift, temperature]) = config.logit_sigmoid {
                let soft = |logit: f32| scale / (1.0 + exp_approx(-(logit + shift) / temperature));
                logits.iter_mut().for_each(|logit| *logit = soft(*logit));
            }
        });
    }
}

/// What the steps of one forward pass share.
pub(super) struct Pass<'a, 'p> {
    pub(super) engine: Engine<'a>,
    pub(super) config: &'a Config,
    weights: &'a Weights,
    rope: &'a RopeTables,
    /// The conversations whose tokens the batch holds.
    parts: &'a mut [Part<'p>],
    acts: &'a mut ActScratch,
    profile: &'a mut Option<Profile>,
    /// Tokens in the batch.
    pub(super) count: usize,
    /// The row of the batch that the rows in a feed-forward network start at.
    first: usize,
    /// The adapters of the batch's tokens, in a model that has them built in.
    switch: Option<&'a mut SwitchScratch>,
}

/// One block's share of a batch.
pub(super) struct LayerRun<'a> {
    pub(super) index: usize,
    spec: &'a LayerSpec,
    /// Rows the block reads: every row when it keeps state for later
    /// tokens, otherwise the active rows.
    inputs: Range<usize>,
    /// Rows whose output is needed.
    pub(super) active: Range<usize>,
}

impl Pass<'_, '_> {
    pub(super) fn lap(&mut self, phase: Phase) {
        lap(self.profile, phase);
    }

    /// Gives what block `layer` reads to the draft models that read it too.
    fn give(&mut self, layer: usize, x: &[f32]) {
        for part in self.parts.iter_mut() {
            if let Some(given) = &mut part.context.given {
                given.take(layer, &x[..part.rows.end * self.config.n_embd]);
            }
        }
    }

    /// Whether a draft model reads what the last block puts out for all tokens.
    fn gives_last(&self) -> bool {
        self.parts.iter().any(|part| {
            let given = part.context.given.as_ref();
            given.is_some_and(|given| given.depth() > self.config.n_layer)
        })
    }

    /// Adds what a control vector has for block `layer` to its outputs.
    fn steer(&self, layer: usize, x: &mut [f32]) {
        if let Some(direction) = self.engine.adapters.direction(layer) {
            for row in x.chunks_exact_mut(direction.len()) {
                for (value, added) in row.iter_mut().zip(direction) {
                    *value += added;
                }
            }
        }
    }

    /// Adds what rows of media bring to the output of block `layer`, in a
    /// model with deepstack blocks ([`Config::deepstack_at`]). `x` holds the
    /// rows of the batch from `first` on. Tokens bring nothing, as their rows
    /// are only the embedding.
    fn deepstack(&self, layer: usize, first: usize, x: &mut [f32]) {
        let (d, width) = (self.config.n_embd, self.config.media_width());
        let stream = self.config.deepstack_at(layer);
        if stream == 0 {
            return;
        }
        let end = first + x.len() / d;
        let added = stream * d..(stream + 1) * d;
        for part in self.parts.iter() {
            let given = part.given_rows();
            if given == 0 || part.embeddings.len() != given * width {
                continue;
            }
            let mut embeddings = part.embeddings.chunks_exact(width);
            for (&token, row) in part.tokens.iter().zip(part.rows.clone()) {
                let Some(embedding) = is_media(token).then(|| embeddings.next()).flatten() else {
                    continue;
                };
                if (first..end).contains(&row) {
                    let out = &mut x[(row - first) * d..(row - first + 1) * d];
                    for (value, add) in out.iter_mut().zip(&embedding[added.clone()]) {
                        *value += add;
                    }
                }
            }
        }
    }

    /// The only conversation of the batch, for the blocks that run one at a
    /// time (RWKV, Inkling).
    pub(super) fn only(&mut self) -> (&mut Context, usize) {
        debug_assert_eq!(self.parts.len(), 1, "these blocks run one conversation");
        let part = &mut self.parts[0];
        (&mut *part.context, part.first_position)
    }

    pub(super) fn multiply(&mut self, x: &[f32], cols: usize, targets: &mut [Target<'_>]) {
        self.engine.multiply(self.acts, x, cols, targets);
    }

    /// DFlash 2: sums up each of `rows`, which half of a layer is about to
    /// read, with those before it. Returns the weights that this made from
    /// them, for what the half puts out.
    fn smear(&mut self, smear: &Smear, rows: &mut [f32]) -> Vec<f32> {
        let d = self.config.n_embd;
        let mut added = vec![0.0; rows.len() / d * smear.added.rows];
        self.multiply(rows, d, &mut [Target::new(&smear.added, &mut added)]);
        smear.apply(&added, false, rows);
        added
    }

    /// Normalizes a row of the hidden state for the output, unless what made
    /// it of several streams did.
    fn normalize_output(&self, hidden: &[f32], out: &mut [f32]) {
        if self.config.normed_streams() {
            return out.copy_from_slice(hidden);
        }
        let (kernels, norm) = (self.engine.kernels, &self.weights.output_norm);
        normalize(kernels, self.config, hidden, norm, out);
    }

    /// Writes the logits of `rows` of the hidden state `x` to `out`. `h` is
    /// scratch.
    fn logits(
        &mut self,
        x: &[f32],
        h: &mut [f32],
        rows: impl ExactSizeIterator<Item = usize>,
        out: &mut [f32],
    ) {
        let (config, weights) = (self.config, self.weights);
        let d = config.n_embd;
        let normalized = &mut h[..rows.len() * d];
        for (row, normalized) in rows.zip(normalized.chunks_exact_mut(d)) {
            self.normalize_output(&x[row * d..][..d], normalized);
        }
        score(&self.engine, self.acts, config, weights, normalized, out);
        self.lap(Phase::Logits);
    }

    /// Multiplies the input rows of `h` by the `kept` targets, whose results
    /// the block keeps for every token, and the active rows by the
    /// `queried` targets. It is one multiply when the rows are the same, so
    /// a generated token wakes the threads once.
    fn project<'t>(
        &mut self,
        h: &[f32],
        run: &LayerRun,
        mut kept: Vec<Target<'t>>,
        mut queried: Vec<Target<'t>>,
    ) {
        // Twice the hidden state in the block of EAGLE-3.
        let d = queried[0].linear.matrix.cols;
        let rows = |range: &Range<usize>| &h[range.start * d..range.end * d];
        if run.inputs == run.active {
            kept.append(&mut queried);
            self.multiply(rows(&run.inputs), d, &mut kept);
        } else {
            self.multiply(rows(&run.inputs), d, &mut kept);
            self.multiply(rows(&run.active), d, &mut queried);
        }
    }

    /// A linear map in the place of attention (DeciLM). Reads the normalized
    /// inputs in `h` and leaves the block's output at the start of `h`.
    fn linear(&mut self, run: &LayerRun, map: &Linear, h: &mut [f32], s: &mut AttentionScratch) {
        let d = self.config.n_embd;
        let rows = run.active.start * d..run.active.end * d;
        let input = &mut s.attended[..rows.len()];
        input.copy_from_slice(&h[rows]);
        let out = &mut h[..input.len()];
        self.multiply(input, d, &mut [Target::new(map, out)]);
        self.lap(Phase::AttentionOut);
    }

    /// An attention block. Reads the normalized inputs in `h` and leaves
    /// the block's output for the active rows at the start of `h`.
    fn attention(
        &mut self,
        run: &LayerRun,
        w: &AttentionWeights,
        h: &mut [f32],
        s: &mut AttentionScratch,
    ) {
        let (config, rope, spec) = (self.config, self.rope, run.spec);
        let kernels = self.engine.kernels;
        let (d, eps) = (config.n_embd, config.inner_eps.unwrap_or(config.norm_eps));
        let (q_dim, kv_dim, head_dim) = (spec.q_dim(), spec.kv_dim(), spec.head_dim);
        let (v_dim, out_dim, value_dim) = (spec.v_dim(), spec.out_dim(), spec.value_width());
        let (count, n_active) = (self.count, run.active.len());
        // One gate per head, or per output from the query projection.
        let n_gates = match &w.gate {
            Some(gate) => gate.rows,
            None => w.q.rows - q_dim,
        };
        let q = &mut s.q[..n_active * w.q.rows];
        let k = &mut s.k[..count * kv_dim];
        let v = &mut s.v[..count * v_dim];
        let gates = &mut s.gates[..n_active * n_gates];

        // Keys and values for every row the cache needs. Queries and gates
        // for the active rows only.
        let mut kept = Vec::with_capacity(4);
        let values = w.values.as_deref();
        if let Some((wk, wv)) = &w.kv {
            kept.push(Target::new(wk, &mut *k));
            // A projection that reads something else comes later.
            let same_input = !matches!(values, Some(Values::Residual(_)));
            if let Some(wv) = wv.as_ref().filter(|_| same_input) {
                kept.push(Target::new(wv, &mut *v));
            }
        }
        let mut queried = Vec::with_capacity(4);
        queried.push(Target::new(&w.q, &mut *q));
        if let Some(wg) = &w.gate {
            queried.push(Target::new(wg, &mut *gates));
        }
        let indexer = s.index.of(&w.indexer);
        if let Some(indexer) = indexer {
            let (rows, parts) = ((count, n_active), (Some(&indexer.keys), &indexer.queries));
            s.index.add_targets(parts, rows, &mut kept, &mut queried);
        }
        self.project(h, run, kept, queried);
        if w.q.rows > q_dim {
            split_gates(q, gates, q_dim, head_dim);
        }
        let q = &mut q[..n_active * q_dim];
        self.lap(Phase::Project);
        if let (Some(values), Some((_, wv))) = (values, &w.kv) {
            let rows = run.inputs.start * kv_dim..run.inputs.end * kv_dim;
            self.values(run, values, wv.as_ref(), h, &mut v[rows], &mut s.values);
        }
        if let Some([of_q, of_k, of_v, _]) = w.switched.as_deref() {
            let part = |rows: &Range<usize>, width: usize| rows.start * width..rows.end * width;
            let (active, inputs) = (&run.active, &run.inputs);
            self.add_switched(of_q, &h[part(active, d)], active.start, q);
            let (x, first) = (&h[part(inputs, d)], inputs.start);
            self.add_switched(of_k, x, first, &mut k[part(inputs, kv_dim)]);
            self.add_switched(of_v, x, first, &mut v[part(inputs, kv_dim)]);
        }

        // Queries and keys are clamped, normalized over all heads or per
        // head, and rotated by position.
        let clamp = |values: &mut [f32]| {
            if config.clamp_qkv > 0.0 {
                let limit = config.clamp_qkv;
                values.iter_mut().for_each(|v| *v = v.clamp(-limit, limit));
            }
        };
        let prepare =
            |row: &mut [f32], norm: &Option<HeadNorm>, angles: &[f32], spatial: Option<&[f32]>| {
                clamp(row);
                if let Some(norm) = norm.as_ref().filter(|_| !config.norm_after_rotation) {
                    norm.apply(kernels, row, eps);
                }
                for head in row.chunks_exact_mut(head_dim) {
                    rotate(&mut head[..spec.rope_dims], angles, config.rope);
                    // SenseNova U1 turns the quarters of the second half by the
                    // line and the column of a place in an image.
                    if let Some(spatial) = spatial {
                        let quarter = head_dim / 4;
                        let (line, column) = head[head_dim / 2..].split_at_mut(quarter);
                        rotate(line, &spatial[..quarter], Rope::Halves);
                        rotate(column, &spatial[quarter..], Rope::Halves);
                    }
                }
                if let Some(norm) = norm.as_ref().filter(|_| config.norm_after_rotation) {
                    norm.apply(kernels, row, eps);
                }
            };
        if let Some((_, wv)) = &w.kv {
            if wv.is_none() && values.is_none() {
                v.copy_from_slice(k);
            }
        }
        let parts = &*self.parts;
        let pool = self.engine.pool;
        let (keys, vals, queries) = (
            SharedOutput(k.as_mut_ptr()),
            SharedOutput(v.as_mut_ptr()),
            SharedOutput(q.as_mut_ptr()),
        );
        each_row(pool, count, q_dim + kv_dim + v_dim, &|token| {
            let (angles, spatial) = (rope.row(run.index, token), rope.spatial(token));
            if w.kv.is_some() {
                // SAFETY: both have a row for each token of the batch, and
                // each token goes to one thread.
                let (key, value) = unsafe {
                    let key = keys.slice(token * kv_dim, kv_dim);
                    (key, vals.slice(token * v_dim, v_dim))
                };
                prepare(key, &w.k_norm, angles, spatial);
                clamp(value);
                if config.value_norm {
                    for head in value.chunks_exact_mut(value_dim) {
                        rms_norm_unit(kernels, head, eps);
                    }
                }
            }
            if !run.active.contains(&token) {
                return;
            }
            // SAFETY: the same, for the tokens that have a query.
            let row = unsafe { queries.slice((token - run.active.start) * q_dim, q_dim) };
            prepare(row, &w.q_norm, angles, spatial);
            let grows = |temperature: &Temperature| !temperature.unrotated || spec.rope_dims == 0;
            if let Some(temperature) = config.temperature.filter(grows) {
                let scale = temperature.at(part_of(parts, token).place(token));
                row.iter_mut().for_each(|value| *value *= scale);
            }
        });
        if w.kv.is_some() {
            for part in self.parts.iter_mut() {
                let (rows, first) = (part.rows.clone(), part.first_position);
                let keys = &k[rows.start * kv_dim..rows.end * kv_dim];
                let values = &v[rows.start * v_dim..rows.end * v_dim];
                let cache = &mut part.context.kv;
                cache.write_rows(pool, run.index, first, keys, values);
            }
        }
        if let Some(indexer) = indexer {
            self.select(run, indexer, h, &mut s.index, &s.slots);
        }
        self.lap(Phase::Rotate);
        if n_active == 0 {
            return;
        }

        if config.alibi > 0.0 && s.slopes.len() != spec.n_head {
            s.slopes = slopes(spec.n_head, config.alibi);
        }

        // A layer without a cache of its own reads an earlier layer's.
        let out = &mut s.attended[..n_active * out_dim];
        let query = Query {
            q,
            first_row: run.active.start,
            causal: config.causal || spec.window > 0 && config.windows_look_back,
            window: spec.window,
            chunked: config.chunked,
            softcap: config.attention_softcap,
            sinks: w.sinks.as_deref(),
            bias: None,
            slopes: &s.slopes,
            selection: s.index.selection_of(spec),
            distances: match &self.weights.extras.cross {
                Some(cross) => cross.distances(run.index),
                None => None,
            },
            encoded: config.borrows_cache(),
            ahead: config.draft.is_some(),
        };
        let source = spec.kv_source.unwrap_or(run.index);
        attend(
            &self.engine,
            self.parts,
            source,
            spec,
            &query,
            &s.slots,
            out,
        );
        self.lap(Phase::Attention);

        if let Some(alpha) = &w.own_value {
            let rows = run.active.start * v_dim..run.active.end * v_dim;
            exclude_own_value(out, &v[rows], spec, alpha, config.own_value_eps);
        }
        if config.unit_heads {
            for head in out.chunks_exact_mut(value_dim) {
                rms_norm_unit(kernels, head, eps);
            }
        }
        // The output is scaled by the sigmoid of its gates, one per element
        // or one per head.
        if config.softplus_gates > 0.0 {
            join::softplus_gates(out, gates, config.softplus_gates);
        } else if n_gates == out_dim {
            for (value, &gate) in out.iter_mut().zip(gates.iter()) {
                *value /= 1.0 + exp_approx(-gate);
            }
        } else if n_gates > 0 {
            for (row, gates) in out
                .chunks_exact_mut(out_dim)
                .zip(gates.chunks_exact(n_gates))
            {
                for (head, &gate) in row.chunks_exact_mut(value_dim).zip(gates) {
                    let scale = 1.0 / (1.0 + (-gate).exp());
                    head.iter_mut().for_each(|value| *value *= scale);
                }
            }
        }
        if let Some(gain) = &w.sub_norm {
            for row in out.chunks_exact_mut(out_dim) {
                rms_norm_in_place(kernels, row, gain, eps);
            }
        }
        let projected = &mut h[..n_active * d];
        self.multiply(out, out_dim, &mut [Target::new(&w.out, &mut *projected)]);
        if let Some([.., of_out]) = w.switched.as_deref() {
            self.add_switched(of_out, out, run.active.start, projected);
        }
        self.lap(Phase::AttentionOut);
    }

    /// A short convolution block. Reads the normalized inputs in `h` and
    /// leaves the block's output for the active rows at the start of `h`.
    fn short_conv(&mut self, run: &LayerRun, w: &ConvWeights, h: &mut [f32], s: &mut ConvScratch) {
        let d = self.config.n_embd;
        let (count, n_active) = (self.count, run.active.len());
        let rows = self.config.conv_kernel - 1;
        let b = &mut s.b[..count * d];
        let signal = &mut s.signal[..count * d];
        let c = &mut s.c[..n_active * d];
        let kept = vec![Target::new(&w.b, &mut *b), Target::new(&w.x, &mut *signal)];
        let queried = vec![Target::new(&w.c, &mut *c)];
        self.project(h, run, kept, queried);
        self.lap(Phase::Project);

        // The convolution reads the inputs b * signal: the saved state of
        // the positions before the batch, then one row per token. A later
        // conversation's state takes the place of the last rows of the one
        // before it, which is done with them by then.
        //
        // One that is centered on its token reads half of its positions after
        // it. Such a model reads a prompt whole, so there are none before the
        // batch, and past the end of what a token sees there are zeros.
        let ahead = match self.config.centered_conv {
            true => rows / 2,
            false => 0,
        };
        let sum = &mut s.sum[..d];
        for part in self.parts.iter_mut() {
            let tokens = part.rows.clone();
            let history = &mut s.history[tokens.start * d..(rows + tokens.end) * d];
            let (state, fresh) = history.split_at_mut(rows * d);
            let conv = &mut part.context.conv;
            conv.read(run.index, part.first_position, state);
            let columns = tokens.start * d..tokens.end * d;
            let inputs = b[columns.clone()].iter().zip(&signal[columns]);
            for (input, (b, signal)) in fresh.iter_mut().zip(inputs) {
                *input = b * signal;
            }
            // Each active token sums the inputs of the `taps` positions that
            // end at its own, weighted per channel, then applies its gate c.
            let first = run.active.start.max(tokens.start);
            for token in first..run.active.end.min(tokens.end) {
                let at = token - run.active.start;
                let gate = &mut c[at * d..(at + 1) * d];
                sum.fill(0.0);
                let own = token - tokens.start;
                let seen = part.sight.end(own, tokens.len());
                for (tap, weights) in w.kernel.chunks_exact(d).enumerate() {
                    let from = own + tap + ahead;
                    if from >= rows + seen {
                        break;
                    }
                    let input = &history[from * d..(from + 1) * d];
                    for ((total, weight), value) in sum.iter_mut().zip(weights).zip(input) {
                        *total += weight * value;
                    }
                }
                for (gate, total) in gate.iter_mut().zip(sum.iter()) {
                    *gate *= total;
                }
            }
            conv.write(run.index, part.first_position, tokens.len(), history);
        }
        self.lap(Phase::Attention);
        self.multiply(
            c,
            d,
            &mut [Target::new(&w.out_proj, &mut h[..n_active * d])],
        );
        self.lap(Phase::AttentionOut);
    }

    /// A feed-forward network on the rows of `h`, which it replaces with its
    /// output. Without a gate, the activation runs on the gate kernel with
    /// the up projection as the gate, against ones.
    fn dense(
        &mut self,
        w: &Dense,
        spec: &LayerSpec,
        h: &mut [f32],
        gate: &mut [f32],
        up: &mut [f32],
    ) {
        let (d, n_ff) = (self.config.n_embd, spec.n_ff);
        let rows = h.len() / d;
        let (gate, up) = (&mut gate[..rows * n_ff], &mut up[..rows * n_ff]);
        match &w.gate {
            Some(wg) => self.multiply(
                h,
                d,
                &mut [Target::new(wg, &mut *gate), Target::new(&w.up, &mut *up)],
            ),
            None => {
                self.multiply(h, d, &mut [Target::new(&w.up, &mut *gate)]);
                up.fill(1.0);
            }
        }
        if let Some([of_gate, of_up, _]) = w.switched.as_deref() {
            self.add_switched(of_gate, h, self.first, gate);
            self.add_switched(of_up, h, self.first, up);
        }
        if spec.sparsity > 0.0 {
            for row in gate.chunks_exact_mut(n_ff) {
                altup::sparsify(row, spec.sparsity);
            }
        }
        self.lap(Phase::FeedForwardUp);
        let activation = spec.activation.unwrap_or(self.config.activation);
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        apply_gate(kernels, pool, activation, gate, up);
        if let Some(gain) = &w.sub_norm {
            for row in gate.chunks_exact_mut(n_ff) {
                rms_norm_in_place(kernels, row, gain, self.config.norm_eps);
            }
        }
        if let Some(divisors) = &w.divisors {
            for row in gate.chunks_exact_mut(n_ff) {
                for (value, divisor) in row.iter_mut().zip(divisors) {
                    *value /= divisor;
                }
            }
        }
        self.lap(Phase::Activation);
        self.multiply(gate, n_ff, &mut [Target::new(&w.down, &mut *h)]);
        if let Some([.., of_down]) = w.switched.as_deref() {
            self.add_switched(of_down, gate, self.first, h);
        }
        self.lap(Phase::FeedForwardDown);
    }

    /// Looks up the experts of `rows` of the batch, for the layers whose
    /// tokens name them.
    fn name_experts(&mut self, w: &Experts, rows: Range<usize>, s: &mut ExpertScratch) {
        s.named.clear();
        let Some(table) = &w.by_token else { return };
        for row in rows {
            let part = part_of(self.parts, row);
            let token = part.tokens[row - part.rows.start];
            // A row of media chooses by its scores, see `experts`. Its
            // places here keep the other rows' in line.
            match is_media(token) {
                true => s.named.extend(std::iter::repeat_n(0, table.used())),
                false => s.named.extend(table.of(self.engine.map, token)),
            }
        }
    }

    /// Whether row `row` of the batch is a row of media rather than a
    /// token.
    fn is_media_row(&self, row: usize) -> bool {
        let part = part_of(self.parts, row);
        is_media(part.tokens[row - part.rows.start])
    }

    /// A mixture of experts on the rows of `h`, which it replaces with its
    /// output. The router picks a few experts for each row, and the row's
    /// output is their outputs summed with the router's weights.
    ///
    /// `dense` holds the buffers of a shared expert.
    fn experts(
        &mut self,
        w: &Experts,
        spec: &LayerSpec,
        h: &mut [f32],
        dense: (&mut [f32], &mut [f32]),
        s: &mut ExpertScratch,
    ) {
        let config = self.config;
        let mut routing = config.routing.expect("a model with experts has routing");
        // A layer may have fewer experts than others, and use fewer.
        (routing.count, routing.used) = (w.count(), spec.experts_used);
        let kernels = self.engine.kernels;
        let d = config.n_embd;
        let rows = h.len() / d;

        // The router's scores, and each row's choice of experts. An early
        // router has made its scores already.
        s.chosen.clear();
        if let Some(depth) = &w.depth {
            self.route_by_depth(w, depth, h, &mut s.depth, &mut s.chosen);
        } else {
            match &w.latent {
                _ if routing.early => {}
                Some(latent) => self.enter_latent(w, latent, &routing, h, s),
                None => {
                    let scores = &mut s.scores[..rows * routing.count];
                    self.multiply(h, d, &mut [Target::new(&w.router, scores)]);
                }
            }
            let scores = &mut s.scores[..rows * routing.count];
            for (index, row) in scores.chunks_exact_mut(routing.count).enumerate() {
                // DeepSeek V4's and V4.1's rows of media choose by the
                // scores with a bias of their own, in every layer.
                let media = w.media_bias.is_some() && self.is_media_row(self.first + index);
                let (bias, named) = match media {
                    true => (w.media_bias.as_deref(), None),
                    false => (
                        w.choice_bias.as_deref(),
                        s.named
                            .get(index * routing.used..(index + 1) * routing.used),
                    ),
                };
                choose(
                    kernels,
                    &routing,
                    bias,
                    named,
                    row,
                    &mut s.taken,
                    &mut s.chosen,
                );
            }
        }
        match &w.latent {
            None => self.run_experts(w, spec, routing.used, h, s),
            Some(_) => self.run_latent(w, spec, rows, s),
        }
        if w.chunks.is_some() {
            s.latent_out[..h.len()].copy_from_slice(h);
        }

        // A shared expert sees every row, scaled by its own gate. Then the
        // chosen experts' outputs are added with their weights.
        match &w.shared {
            Some((shared, shared_gate)) => {
                let gates = &mut s.shared_gates[..rows];
                match shared_gate {
                    Some(linear) => {
                        self.multiply(h, d, &mut [Target::new(linear, &mut *gates)]);
                        gates
                            .iter_mut()
                            .for_each(|g| *g = 1.0 / (1.0 + (-*g).exp()));
                    }
                    None => gates.fill(1.0),
                }
                self.dense(shared, spec, h, dense.0, dense.1);
                if let Some(gain) = &w.shared_norm {
                    for row in h.chunks_exact_mut(d) {
                        rms_norm_in_place(kernels, row, gain, config.norm_eps);
                    }
                }
                for (row, &g) in h.chunks_exact_mut(d).zip(gates.iter()) {
                    row.iter_mut().for_each(|value| *value *= g);
                }
            }
            None => h.fill(0.0),
        }
        match &w.latent {
            None => add_experts(self.engine.pool, h, d, s),
            Some(latent) => self.leave_latent(latent, h, s),
        }
        if w.shared.is_some() && routing.shared_scale != 1.0 {
            h.iter_mut()
                .for_each(|value| *value *= routing.shared_scale);
        }
        if let Some(chunks) = &w.chunks {
            self.chunk_experts(chunks, spec, &routing, h, s);
        }
    }

    /// Runs the experts chosen for each row of `input`, `used` for a row, and
    /// leaves their outputs in the scratch for [`add_experts`]. A choice of
    /// [`NO_EXPERT`] is none.
    ///
    /// The rows are sorted by expert, so each expert multiplies all of its
    /// rows at once, and every expert in use runs in the same multiply. A
    /// generated token wakes the threads twice per layer, not twice per
    /// expert.
    fn run_experts(
        &mut self,
        w: &Experts,
        spec: &LayerSpec,
        used: usize,
        input: &[f32],
        s: &mut ExpertScratch,
    ) {
        let (kernels, config) = (self.engine.kernels, self.config);
        let weigh_inputs = config.routing.is_some_and(|routing| routing.weigh_inputs);
        let (count, width, n_ff) = (w.count(), w.width(), w.up.rows);

        // Sort the pairs of row and expert by expert.
        s.starts.clear();
        s.starts.resize(count + 1, 0);
        for &(expert, _) in &s.chosen {
            if expert != NO_EXPERT {
                s.starts[expert + 1] += 1;
            }
        }
        for expert in 0..count {
            s.starts[expert + 1] += s.starts[expert];
        }
        let total = s.starts[count];
        s.next.clear();
        s.next.extend_from_slice(&s.starts[..count]);
        s.pairs.clear();
        s.pairs.resize(total, (0, 0.0));
        for (index, &(expert, weight)) in s.chosen.iter().enumerate() {
            if expert != NO_EXPERT {
                s.pairs[s.next[expert]] = (index / used, weight);
                s.next[expert] += 1;
            }
        }
        s.groups.clear();
        s.linears.clear();
        s.group_experts.clear();
        for expert in 0..count {
            let group = s.starts[expert]..s.starts[expert + 1];
            if !group.is_empty() {
                s.groups.push(group);
                s.group_experts.push(expert);
                s.linears.extend(w.gate.map(|gate| gate.expert(expert)));
                s.linears
                    .extend([w.up.expert(expert), w.down.expert(expert)]);
            }
        }
        let inputs = &mut s.inputs[..total * width];
        for (own, (row, weight)) in inputs.chunks_exact_mut(width).zip(&mut s.pairs) {
            own.copy_from_slice(&input[*row * width..(*row + 1) * width]);
            if weigh_inputs {
                own.iter_mut().for_each(|value| *value *= *weight);
                *weight = 1.0;
            }
        }

        // Every expert's gate and up projections in one multiply. Without
        // gates, the up projections take their place, against ones.
        let gated = w.gate.is_some();
        let maps_each = if gated { 3 } else { 2 };
        let (gate, up) = (&mut s.gate[..total * n_ff], &mut s.up[..total * n_ff]);
        if !gated {
            up.fill(1.0);
        }
        let mut targets = Vec::with_capacity(2 * s.groups.len());
        let (mut gate_rest, mut up_rest) = (&mut *gate, &mut *up);
        for (group, maps) in s.groups.iter().zip(s.linears.chunks_exact(maps_each)) {
            let size = group.len() * n_ff;
            let (gate_part, gate_tail) = std::mem::take(&mut gate_rest).split_at_mut(size);
            let (up_part, up_tail) = std::mem::take(&mut up_rest).split_at_mut(size);
            (gate_rest, up_rest) = (gate_tail, up_tail);
            for (linear, out) in maps[..maps_each - 1].iter().zip([gate_part, up_part]) {
                targets.push(Target {
                    linear,
                    out,
                    inputs: Some(group.clone()),
                });
            }
        }
        self.multiply(inputs, width, &mut targets);
        drop(targets);
        // A scale per expert comes first, then the biases, as llama.cpp
        // applies them.
        let [gate_scale, up_scale, down_scale] = &w.scales;
        scale_experts(
            gate_scale.as_deref(),
            &s.groups,
            &s.group_experts,
            n_ff,
            gate,
        );
        scale_experts(up_scale.as_deref(), &s.groups, &s.group_experts, n_ff, up);
        if let Some([gate_bias, up_bias, _]) = &w.biases {
            let map = self.engine.map;
            for (values, bias) in [(&mut *gate, gate_bias), (&mut *up, up_bias)] {
                add_expert_biases(
                    map,
                    bias,
                    &s.groups,
                    &s.group_experts,
                    n_ff,
                    values,
                    &mut s.bias,
                );
            }
        }
        self.lap(Phase::FeedForwardUp);
        let activation = spec.expert_activation.unwrap_or(config.activation);
        apply_gate(kernels, self.engine.pool, activation, gate, up);
        self.lap(Phase::Activation);

        // Every expert's down projection, each on its own rows.
        let out = &mut s.out[..total * width];
        let mut targets = Vec::with_capacity(s.groups.len());
        let mut rest = &mut *out;
        for (group, maps) in s.groups.iter().zip(s.linears.chunks_exact(maps_each)) {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(group.len() * width);
            rest = tail;
            targets.push(Target {
                linear: &maps[maps_each - 1],
                out: part,
                inputs: Some(group.clone()),
            });
        }
        self.multiply(gate, n_ff, &mut targets);
        drop(targets);
        scale_experts(
            down_scale.as_deref(),
            &s.groups,
            &s.group_experts,
            width,
            out,
        );
        if let Some([_, _, down_bias]) = &w.biases {
            let map = self.engine.map;
            add_expert_biases(
                map,
                down_bias,
                &s.groups,
                &s.group_experts,
                width,
                out,
                &mut s.bias,
            );
        }
        match &w.post_norm {
            None => {}
            Some(ExpertNorm::Shared(gain)) => self.normalize_experts(gain, out),
            Some(ExpertNorm::Each(gains)) => {
                self.normalize_each(gains, &s.groups, &s.group_experts, out, &mut s.bias);
            }
        }
        self.lap(Phase::FeedForwardDown);
    }

    /// Gemma 4's per-layer inputs for each token: its own row of the
    /// per-layer embeddings, plus a projection of its main embedding that
    /// is normalized layer by layer. EmbeddingGemma 2's are that projection.
    fn per_layer_inputs(&mut self, w: &PerLayerInputs, x: &[f32], s: &mut PerLayerScratch) {
        let config = self.config;
        let (d, per) = (config.n_embd, config.per_layer_embd);
        let width = per * config.n_layer;
        let inputs = &mut s.inputs[..self.count * width];
        self.multiply(x, d, &mut [Target::new(&w.model_proj, &mut *inputs)]);
        let projection_scale = 1.0 / (d as f32).sqrt();
        let embedding_scale = (per as f32).sqrt();
        let tokens = self.parts.iter().flat_map(|part| part.tokens);
        for (row, &token) in inputs.chunks_exact_mut(width).zip(tokens) {
            for input in row.chunks_exact_mut(per) {
                input
                    .iter_mut()
                    .for_each(|value| *value *= projection_scale);
                rms_norm_in_place(self.engine.kernels, input, &w.proj_norm, config.norm_eps);
            }
            let Some(token_embd) = &w.token_embd else {
                continue;
            };
            // Rows in the place of tokens have the padding token's.
            let token = if is_media(token) { 0 } else { token };
            read_row(self.engine.map, token_embd, token as usize, &mut s.row);
            for (input, embedded) in row.chunks_exact_mut(per).zip(s.row.chunks_exact(per)) {
                for (value, embedded) in input.iter_mut().zip(embedded) {
                    *value =
                        (*value + embedded * embedding_scale) * std::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }
    }

    /// Each token's own row of the per-layer embeddings, as it is, for a GPU
    /// that makes the rest of the per-layer inputs.
    fn per_layer_rows(&mut self, w: &PerLayerInputs, s: &mut PerLayerScratch) {
        let config = self.config;
        let width = config.per_layer_embd * config.n_layer;
        let Some(token_embd) = &w.token_embd else {
            return;
        };
        let inputs = &mut s.inputs[..self.count * width];
        let tokens = self.parts.iter().flat_map(|part| part.tokens);
        for (row, &token) in inputs.chunks_exact_mut(width).zip(tokens) {
            // Rows in the place of tokens have the padding token's.
            let token = if is_media(token) { 0 } else { token };
            read_row(self.engine.map, token_embd, token as usize, row);
        }
    }

    /// Adds a block's per-layer input to the active rows `x`: the hidden
    /// state picks what it needs from the input through a gate, and the
    /// result is projected back up. `h` is scratch for the update.
    fn per_layer_update(
        &mut self,
        run: &LayerRun,
        w: &PerLayerWeights,
        x: &mut [f32],
        h: &mut [f32],
        s: &mut PerLayerScratch,
    ) {
        let config = self.config;
        let (d, per, n_active) = (config.n_embd, config.per_layer_embd, run.active.len());
        let width = per * config.n_layer;
        let gate = &mut s.gate[..n_active * per];
        self.multiply(x, d, &mut [Target::new(&w.gate, &mut *gate)]);
        self.lap(Phase::FeedForwardUp);
        for (gate, token) in gate.chunks_exact_mut(per).zip(run.active.clone()) {
            let start = token * width + run.index * per;
            self.engine
                .kernels
                .gelu_mul(gate, &s.inputs[start..start + per]);
        }
        self.lap(Phase::Activation);
        self.multiply(gate, per, &mut [Target::new(&w.proj, &mut *h)]);
        self.lap(Phase::FeedForwardDown);
        add_residual(
            (self.engine.kernels, self.engine.pool),
            x,
            h,
            Some(&w.post_norm),
            d,
            config.norm_eps,
            1.0,
        );
    }
}

/// Stands for an expert where a row runs fewer than others.
const NO_EXPERT: usize = usize::MAX;

/// Adds the outputs of the experts that ran, with their weights, to `sum`,
/// which is `width` wide.
fn add_experts(pool: &ThreadPool, sum: &mut [f32], width: usize, s: &ExpertScratch) {
    /// Elements of outputs that are worth a thread. One thread adds a few of
    /// them per nanosecond, and waking another costs about a microsecond.
    const GRAIN: usize = 16 * 1024;
    let rows = sum.len() / width;
    let used = s.pairs.len().div_ceil(rows.max(1));
    let grain = GRAIN.div_ceil((width * used).max(1));
    let sum = SharedOutput(sum.as_mut_ptr());
    // The outputs are sorted by expert. Each thread looks for its own rows
    // in all of them, so a row's sum does not depend on the threads.
    pool.ranges(rows, grain, &|range| {
        for (output, &(row, weight)) in s.out.chunks_exact(width).zip(&s.pairs) {
            if range.contains(&row) {
                // A plain loop. `Kernels::axpy` made generation 1.5 percent
                // slower on a Cortex-A76.
                // SAFETY: `sum` holds `rows` rows, and each goes to one thread.
                let to = unsafe { sum.slice(row * width, width) };
                for (value, x) in to.iter_mut().zip(output) {
                    *value += weight * x;
                }
            }
        }
    });
}

/// Picks the experts for one row of router scores, as llama.cpp does. The
/// scores become probabilities, the best `routing.used` of them (after the
/// choice bias) are chosen, or those in `named`, and their probabilities
/// become the weights. Some models choose by the scores before they become
/// probabilities.
pub(super) fn choose(
    kernels: &Kernels,
    routing: &Routing,
    bias: Option<&[f32]>,
    named: Option<&[u32]>,
    scores: &mut [f32],
    taken: &mut Vec<bool>,
    chosen: &mut Vec<(usize, f32)>,
) {
    let weigh = |scores: &mut [f32]| match routing.gating {
        Gating::Softmax => kernels.softmax(scores),
        Gating::Sigmoid => scores
            .iter_mut()
            .for_each(|score| *score = 1.0 / (1.0 + (-*score).exp())),
        Gating::SoftmaxChosen => {}
        Gating::SqrtSoftplus => scores.iter_mut().for_each(|score| {
            let softplus = match *score > 20.0 {
                true => *score,
                false => score.exp().ln_1p(),
            };
            *score = softplus.sqrt();
        }),
    };
    if !routing.by_scores {
        weigh(scores);
    }
    taken.clear();
    taken.resize(scores.len(), false);
    if routing.groups > 1 {
        keep_best_groups(routing, bias, scores, taken);
    }
    let first = chosen.len();
    for &expert in named.unwrap_or_default() {
        chosen.push((expert as usize, scores[expert as usize]));
    }
    for _ in chosen.len() - first..routing.used {
        let mut best: Option<(usize, f32)> = None;
        for (expert, &score) in scores.iter().enumerate() {
            let key = score + bias.map_or(0.0, |bias| bias[expert]);
            if !taken[expert] && best.is_none_or(|(_, top)| key > top) {
                best = Some((expert, key));
            }
        }
        let Some((expert, _)) = best else { break };
        taken[expert] = true;
        chosen.push((expert, scores[expert]));
    }
    let weights = &mut chosen[first..];
    if routing.by_scores {
        weigh(scores);
        weights.iter_mut().for_each(|w| w.1 = scores[w.0]);
    }
    if routing.gating == Gating::SoftmaxChosen {
        let top = weights
            .iter()
            .fold(f32::NEG_INFINITY, |top, w| top.max(w.1));
        weights.iter_mut().for_each(|w| w.1 = (w.1 - top).exp());
        let sum: f32 = weights.iter().map(|w| w.1).sum();
        weights.iter_mut().for_each(|w| w.1 /= sum);
    }
    if routing.normalize {
        // The floor is llama.cpp's, so a row of tiny weights stays finite.
        let sum = weights.iter().map(|w| w.1).sum::<f32>();
        let sum = match routing.sum_eps {
            0.0 => sum.max(6.103_515_6e-5),
            eps => sum + eps,
        };
        weights.iter_mut().for_each(|w| w.1 /= sum);
    }
    if routing.scale != 1.0 {
        weights.iter_mut().for_each(|w| w.1 *= routing.scale);
    }
}

/// Routing limited to groups of experts (DeepSeek V3), as llama.cpp does
/// it: each group is rated by the sum of its two best scores after the
/// choice bias, and the experts outside the `routing.groups_used` best
/// groups are marked as taken, so that none of them is chosen.
fn keep_best_groups(routing: &Routing, bias: Option<&[f32]>, scores: &[f32], taken: &mut [bool]) {
    let size = routing.count / routing.groups;
    let key = |expert: usize| scores[expert] + bias.map_or(0.0, |bias| bias[expert]);
    let rating = |group: usize| {
        let (mut best, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for expert in group * size..(group + 1) * size {
            let key = key(expert);
            if key > best {
                (best, second) = (key, best);
            } else if key > second {
                second = key;
            }
        }
        if size > 1 { best + second } else { best }
    };
    // Every group starts out of reach, and the best ones are let back in
    // one at a time. A group's first expert tells whether it is in.
    taken.fill(true);
    for _ in 0..routing.groups_used {
        let mut best: Option<(usize, f32)> = None;
        for group in (0..routing.groups).filter(|&group| taken[group * size]) {
            let rating = rating(group);
            if best.is_none_or(|(_, top)| rating > top) {
                best = Some((group, rating));
            }
        }
        let Some((group, _)) = best else { break };
        taken[group * size..(group + 1) * size].fill(false);
    }
}

/// Adds each expert's bias row to the rows routed to it. `values` holds
/// `width` floats per row, in the grouped order.
fn add_expert_biases(
    map: &Mapping,
    biases: &Matrix,
    groups: &[Range<usize>],
    experts: &[usize],
    width: usize,
    values: &mut [f32],
    row: &mut Vec<f32>,
) {
    row.resize(width, 0.0);
    for (group, &expert) in groups.iter().zip(experts) {
        read_row(map, biases, expert, row);
        for values in values[group.start * width..group.end * width].chunks_exact_mut(width) {
            values
                .iter_mut()
                .zip(row.iter())
                .for_each(|(value, bias)| *value += bias);
        }
    }
}

/// OpenAI's SwiGLU: with `x = min(g, 7)` and `y = clamp(u, -7, 7)`, the
/// result is `x * sigmoid(1.702 * x) * (y + 1)`. It is computed as the SiLU
/// kernel's `silu(a) * b`, with `a = 1.702 * x` and `b = (y + 1) / 1.702`,
/// so that it runs on the fast kernel.
fn swiglu_oai(kernels: &Kernels, gate: &mut [f32], up: &mut [f32]) {
    const ALPHA: f32 = 1.702;
    const LIMIT: f32 = 7.0;
    for (g, u) in gate.iter_mut().zip(up.iter_mut()) {
        *g = ALPHA * g.min(LIMIT);
        *u = (u.clamp(-LIMIT, LIMIT) + 1.0) / ALPHA;
    }
    kernels.silu_mul(gate, up);
}

/// Applies the gate of the feed-forward network: `gate = act(gate) * up`.
/// Large batches are split between the threads.
pub(super) fn apply_gate(
    kernels: &Kernels,
    pool: &ThreadPool,
    activation: Activation,
    gate: &mut [f32],
    up: &mut [f32],
) {
    /// Elements per parallel piece. Fewer are not worth waking a thread for.
    const GRAIN: usize = 16 * 1024;
    let apply = |gate: &mut [f32], up: &mut [f32]| match activation {
        Activation::Silu => kernels.silu_mul(gate, up),
        Activation::Gelu => kernels.gelu_mul(gate, up),
        Activation::GeluExact => {
            kernels.gelu_exact(gate);
            for (g, &mut u) in gate.iter_mut().zip(up) {
                *g *= u;
            }
        }
        Activation::GeluQuick => {
            // The SiLU of a multiple, over that multiple.
            gate.iter_mut().for_each(|g| *g *= 1.702);
            up.iter_mut().for_each(|u| *u /= 1.702);
            kernels.silu_mul(gate, up);
        }
        Activation::SwigluOai => swiglu_oai(kernels, gate, up),
        Activation::SiluClamped {
            gate: cap,
            up: limit,
        } => {
            gate.iter_mut().for_each(|g| *g = g.min(cap));
            up.iter_mut().for_each(|u| *u = u.clamp(-limit, limit));
            kernels.silu_mul(gate, up);
        }
        Activation::Situ { beta, linear } => situ(gate, up, beta, linear),
        Activation::Relu => {
            for (g, &mut u) in gate.iter_mut().zip(up) {
                *g = g.max(0.0) * u;
            }
        }
        Activation::ReluSquared => {
            for (g, &mut u) in gate.iter_mut().zip(up) {
                let positive = g.max(0.0);
                *g = positive * positive * u;
            }
        }
        Activation::ReluSquaredCapped(cap) => {
            for (g, &mut u) in gate.iter_mut().zip(up) {
                let positive = cap * tanh_approx(g.max(0.0) / cap);
                *g = positive * positive * u;
            }
        }
        Activation::Xielu {
            alpha_n,
            alpha_p,
            beta,
            eps,
        } => {
            for (g, &mut u) in gate.iter_mut().zip(up) {
                let x = *g;
                let curve = if x > 0.0 {
                    alpha_p * x * x
                } else {
                    (x.min(eps).exp_m1() - x) * alpha_n
                };
                *g = (curve + beta * x) * u;
            }
        }
    };
    let n = gate.len().min(up.len());
    if n <= GRAIN || pool.threads() == 1 {
        return apply(&mut gate[..n], &mut up[..n]);
    }
    let (gates, ups) = (
        SharedOutput(gate.as_mut_ptr()),
        SharedOutput(up.as_mut_ptr()),
    );
    pool.ranges(n, GRAIN, &|range| {
        // SAFETY: the ranges are disjoint and lie inside `gate` and `up`.
        let gate = unsafe { gates.slice(range.start, range.len()) };
        let up = unsafe { ups.slice(range.start, range.len()) };
        apply(gate, up);
    });
}

/// Inkling's SiTU, as llama.cpp computes it: the gate soft-capped at `beta`
/// times its sigmoid, times the up projection soft-capped at `linear`. The
/// result goes to `gate`.
fn situ(gate: &mut [f32], up: &[f32], beta: f32, linear: f32) {
    for (g, &u) in gate.iter_mut().zip(up) {
        let up = if linear > 0.0 {
            linear * tanh_approx(u / linear)
        } else {
            u
        };
        *g = beta * tanh_approx(*g / beta) / (1.0 + exp_approx(-*g)) * up;
    }
}

/// Multiplies each expert's output rows by its scale. `values` holds the
/// rows of `groups` back to back, `width` floats each, and `experts` names
/// each group's expert.
fn scale_experts(
    scales: Option<&[f32]>,
    groups: &[Range<usize>],
    experts: &[usize],
    width: usize,
    values: &mut [f32],
) {
    let Some(scales) = scales else { return };
    for (group, &expert) in groups.iter().zip(experts) {
        let scale = scales[expert];
        values[group.start * width..group.end * width]
            .iter_mut()
            .for_each(|value| *value *= scale);
    }
}

/// Adds a block's output to the hidden state, normalizing it first when the
/// model has a post-norm, and scaling it when the model scales residuals.
fn add_residual(
    (kernels, pool): (&Kernels, &ThreadPool),
    x: &mut [f32],
    update: &mut [f32],
    post_norm: Option<&[f32]>,
    d: usize,
    eps: f32,
    scale: f32,
) {
    let rows = x.len().min(update.len()) / d;
    let (x, update) = (
        SharedOutput(x.as_mut_ptr()),
        SharedOutput(update.as_mut_ptr()),
    );
    each_row(pool, rows, d, &|row| {
        // SAFETY: both hold `rows` rows, and each goes to one thread.
        let (row, update) = unsafe { (x.slice(row * d, d), update.slice(row * d, d)) };
        if let Some(weight) = post_norm {
            rms_norm_in_place(kernels, update, weight, eps);
        }
        if scale != 1.0 {
            update.iter_mut().for_each(|delta| *delta *= scale);
        }
        for (value, delta) in row.iter_mut().zip(update.iter()) {
            *value += delta;
        }
    });
}

/// Calls `body` for every row of a batch of rows that are `d` wide, split
/// between the threads of `pool` where the rows are worth waking them for.
fn each_row(pool: &ThreadPool, rows: usize, d: usize, body: &(dyn Fn(usize) + Sync)) {
    /// Elements a thread takes at once, and the most that one thread does
    /// alone. A thread passes over a few elements per nanosecond, and waking
    /// the others costs about a microsecond.
    const GRAIN: usize = 4 * 1024;
    const ALONE: usize = 16 * 1024;
    let grain = match rows * d {
        ..=ALONE => rows,
        _ => GRAIN.div_ceil(d.max(1)),
    };
    pool.ranges(rows, grain, &|range| range.for_each(body));
}

/// [`normalize`] for every row of `x`, split between the threads of `pool`.
pub(super) fn normalize_rows(
    kernels: &Kernels,
    pool: &ThreadPool,
    config: &Config,
    x: &[f32],
    norm: &Norm,
    out: &mut [f32],
) {
    let d = config.n_embd;
    assert_eq!(x.len(), out.len());
    let out = SharedOutput(out.as_mut_ptr());
    each_row(pool, x.len() / d, d, &|row| {
        let part = row * d..(row + 1) * d;
        // SAFETY: `out` is as long as `x`, and each row goes to one thread.
        let out = unsafe { out.slice(part.start, d) };
        normalize(kernels, config, &x[part], norm, out);
    });
}
