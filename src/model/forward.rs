//! The forward pass: token ids in, next-token logits out.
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
//! token. DeepSeek's latent attention is in `forward/mla.rs`. The
//! differences between architectures are all in [`Config`] and in which
//! optional tensors a layer has.
//!
//! A Mamba block mixes positions through a recurrent state instead, and
//! most Mamba models have no feed-forward network. `forward/mamba.rs` has
//! its math.

mod altup;
mod delta;
mod inkling;
mod mamba;
mod mla;

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::kernels::{self, Kernels, exp_approx, tanh_approx};
use crate::tensor::quant::dequantize_row;
use crate::threads::{ThreadPool, default_batch_threads, default_threads};

use super::Model;
use super::config::{Activation, Config, Gating, LayerSpec, Mixer, Routing};
use super::context::Context;
use super::matmul::{ActScratch, Engine, SharedOutput, Target};
use super::profile::{Phase, Profile, lap};
use super::rope::{RopeTables, rope_factors, rotate};
use super::rwkv::{self, RwkvScratch};
use super::session::SessionConfig;
use super::weights::{
    AttentionWeights, ConvWeights, Dense, Experts, FeedForward, Linear, Matrix, MixerWeights, Norm,
    PerLayerInputs, PerLayerWeights, Weights,
};
use altup::AltupScratch;
use delta::DeltaScratch;
use inkling::{Buffers, InklingScratch};
use mamba::MambaScratch;
use mla::MlaScratch;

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

/// Rows of logits computed together when every token's are wanted. Each is
/// a float per vocabulary entry, half a megabyte for the larger ones.
pub(super) const LOGIT_ROWS: usize = 8;

/// Receives what is computed for each token: the token's row in the batch
/// and its floats.
pub(super) type Each<'e> = &'e mut dyn FnMut(usize, &[f32]);

/// What a batch is evaluated for.
pub(super) enum Want<'e> {
    /// What later tokens need, and nothing else.
    State,
    /// The logits after the last token.
    Last(&'e mut [f32]),
    /// The logits after every token, at most [`LOGIT_ROWS`], row after row.
    Rows(&'e mut [f32]),
    /// The same for any number of tokens, one after the other.
    Logits(Each<'e>),
    /// The final hidden state of every token, normalized.
    Hidden(Each<'e>),
}

/// One conversation's tokens in a batch.
pub(super) struct Part<'a> {
    context: &'a mut Context,
    tokens: &'a [u32],
    /// The rows of the batch they are.
    rows: Range<usize>,
    /// Context position of the first one.
    first_position: usize,
}

impl<'a> Part<'a> {
    /// The next `tokens` of a conversation.
    pub fn new(context: &'a mut Context, tokens: &'a [u32]) -> Part<'a> {
        Part {
            first_position: context.tokens.len(),
            context,
            tokens,
            rows: 0..0,
        }
    }

    /// The context position of a row of the batch.
    fn position(&self, row: usize) -> usize {
        self.first_position + row - self.rows.start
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
fn normalize(kernels: &Kernels, config: &Config, x: &[f32], norm: &Norm, out: &mut [f32]) {
    let eps = config.norm_eps;
    if config.layer_norm {
        standardize(x, eps, out);
        for (value, gain) in out.iter_mut().zip(&norm.gain) {
            *value *= gain;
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

/// RMS normalization with a learned gain: `out = x / rms(x) * weight`.
fn rms_norm(kernels: &Kernels, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let scale = 1.0 / (kernels.sum_squares(x) / x.len() as f32 + eps).sqrt();
    for ((out, value), gain) in out.iter_mut().zip(x).zip(weight) {
        *out = value * scale * gain;
    }
}

/// [`rms_norm`] in place.
fn rms_norm_in_place(kernels: &Kernels, x: &mut [f32], weight: &[f32], eps: f32) {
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

/// A query or key norm that applies to each head on its own.
fn head_norm(norm: &Option<Vec<f32>>, head_dim: usize) -> Option<&[f32]> {
    norm.as_deref().filter(|weight| weight.len() == head_dim)
}

/// A query or key norm that applies to all heads together (OLMoE).
fn whole_norm(norm: &Option<Vec<f32>>, head_dim: usize) -> Option<&[f32]> {
    norm.as_deref().filter(|weight| weight.len() != head_dim)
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
fn read_row(map: &Mapping, matrix: &Matrix, row: usize, out: &mut [f32]) {
    let start = matrix.offset + row * matrix.row_bytes;
    dequantize_row(
        matrix.ty,
        &map.as_slice()[start..start + matrix.row_bytes],
        out,
    );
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
    /// Attention scores and a scaled query, one pair per thread slot.
    slots: Slots,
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
    /// The feed-forward gate and up projections.
    gate: Vec<f32>,
    up: Vec<f32>,
    /// The normalized input of a parallel block, kept for its feed-forward
    /// network or for a Mamba block beside attention, while attention runs.
    /// Empty for other models.
    parallel: Vec<f32>,
    experts: ExpertScratch,
    per_layer: PerLayerScratch,
    altup: AltupScratch,
    rwkv: RwkvScratch,
    mla: MlaScratch,
    inkling: InklingScratch,
    acts: ActScratch,
    rope: RopeTables,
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
    pool: ThreadPool,
    /// Threads for reading prompts, when their number differs.
    batch_pool: Option<ThreadPool>,
    /// Tokens evaluated together at most.
    batch: usize,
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
}

impl Worker {
    /// Makes the threads and the buffers for contexts of `n_ctx` tokens.
    pub fn new(model: Arc<Model>, config: &SessionConfig, n_ctx: usize) -> Result<Worker> {
        let c = model.config();
        let batch = match config.batch {
            0 if c.routing.is_some() => DEFAULT_BATCH_EXPERTS,
            0 => DEFAULT_BATCH,
            chosen => chosen,
        };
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
        if threads > 4096 || batch_threads > 4096 || batch > 1 << 16 {
            return Err(Error::invalid("thread count or batch size out of range"));
        }
        let kernels = config.kernels.unwrap_or_else(kernels::best);
        let pool = ThreadPool::new(threads);
        let batch_pool = (batch_threads != threads).then(|| ThreadPool::new(batch_threads));

        let d = c.n_embd;
        let conv_scratch = if c.layers.iter().any(|layer| layer.mixer == Mixer::ShortConv) {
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
            .find_map(|layer| match (layer.mixer, layer.beside) {
                (Mixer::Mamba(ssm), _) | (_, Some(ssm)) => Some(MambaScratch::new(&ssm, batch)),
                _ => None,
            })
            .unwrap_or_default();
        let delta = c
            .layers
            .iter()
            .find_map(|layer| match layer.mixer {
                Mixer::DeltaNet(shape) => Some(DeltaScratch::new(&shape, batch)),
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
        let attention = model
            .weights()
            .layers
            .iter()
            .zip(&c.layers)
            .filter_map(|(layer, spec)| match &layer.mixer {
                MixerWeights::Attention(weights) => Some((weights, spec)),
                _ => None,
            });
        let (mut n_gates, mut n_query_rows) = (0, c.max_q_dim());
        for (weights, spec) in attention {
            let gates = match &weights.gate {
                Some(gate) => gate.rows,
                None => weights.q.rows - spec.q_dim(),
            };
            n_gates = n_gates.max(gates);
            n_query_rows = n_query_rows.max(weights.q.rows);
        }
        let (q_dim, kv_dim, n_ff) = (c.max_q_dim(), c.max_kv_dim(), c.max_n_ff());
        let experts = match &c.routing {
            Some(routing) => {
                let n_ff_expert = c
                    .layers
                    .iter()
                    .map(|layer| layer.n_ff_expert)
                    .max()
                    .unwrap_or(0);
                let pairs = batch * routing.used;
                ExpertScratch {
                    scores: vec![0.0; batch * routing.count],
                    inputs: vec![0.0; pairs * d],
                    gate: vec![0.0; pairs * n_ff_expert],
                    up: vec![0.0; pairs * n_ff_expert],
                    out: vec![0.0; pairs * d],
                    shared_gates: vec![0.0; batch],
                    ..ExpertScratch::default()
                }
            }
            None => ExpertScratch::default(),
        };
        let scratch = Scratch {
            x: vec![0.0; batch * d],
            h: vec![0.0; batch * d],
            attention: AttentionScratch {
                q: vec![0.0; batch * n_query_rows],
                k: vec![0.0; batch * kv_dim],
                v: vec![0.0; batch * kv_dim],
                attended: vec![0.0; batch * q_dim],
                gates: vec![0.0; batch * n_gates],
                slots: Slots(
                    (0..threads.max(batch_threads))
                        .map(|_| UnsafeCell::new((Vec::new(), Vec::new())))
                        .collect(),
                ),
            },
            conv: conv_scratch,
            mamba,
            delta,
            gate: vec![0.0; batch * n_ff],
            // RWKV's channel mixing has no up projection.
            up: vec![0.0; if c.rwkv.is_some() { 0 } else { batch * n_ff }],
            parallel: if c.parallel || c.layers.iter().any(|layer| layer.beside.is_some()) {
                vec![0.0; batch * d]
            } else {
                Vec::new()
            },
            experts,
            per_layer,
            altup: match &model.weights().altup {
                Some(altup) => AltupScratch::new(altup, batch, d, per),
                None => AltupScratch::default(),
            },
            rwkv: RwkvScratch::new(c, model.weights(), batch),
            mla: MlaScratch::new(&model, batch),
            inkling: InklingScratch::new(c, batch),
            acts: ActScratch::default(),
            rope: RopeTables::new(c, rope_factors(&model, n_ctx)),
        };
        let state_end = (0..c.n_layer)
            .rev()
            .find(|&index| Context::keeps(c, index))
            .map_or(0, |index| index + 1);
        Ok(Worker {
            model,
            kernels,
            pool,
            batch_pool,
            batch,
            state_end,
            scratch,
            rows: Vec::new(),
            profile: None,
        })
    }

    /// A buffer for the logits of several sessions.
    pub fn rows(&mut self) -> &mut Vec<f32> {
        &mut self.rows
    }

    /// The kernels this computes with.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// Tokens evaluated together at most.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Threads that generate.
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Threads that read prompts.
    pub fn batch_threads(&self) -> usize {
        self.batch_pool.as_ref().unwrap_or(&self.pool).threads()
    }

    /// How positions are rotated.
    pub fn rope(&self) -> &RopeTables {
        &self.scratch.rope
    }

    /// Whether the tokens of several conversations can run as one batch.
    pub fn batches_parts(&self) -> bool {
        // RWKV's and Inkling's blocks run one conversation at a time.
        self.model.weights().inkling.is_none() && self.model.config().rwkv.is_none()
    }

    /// Starts or stops timing the stages of every forward pass. Starting
    /// resets the timings.
    pub fn set_profiling(&mut self, on: bool) {
        self.profile = on.then(Profile::new);
        self.scratch.acts.set_timing(on);
    }

    /// The stage timings gathered since profiling was turned on.
    pub fn profile(&self) -> Option<Profile> {
        let mut profile = self.profile.clone()?;
        profile.quantize = self.scratch.acts.quantize_time();
        Some(profile)
    }

    /// Multiplies the vector `x` by `linear`.
    pub fn apply(&mut self, linear: &Linear, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; linear.rows];
        let engine = Engine {
            kernels: self.kernels,
            pool: self.batch_pool.as_ref().unwrap_or(&self.pool),
            map: self.model.gguf().mapping(),
            adapters: self.model.adapters(),
        };
        let mut targets = [Target::new(linear, &mut out)];
        engine.multiply(&mut self.scratch.acts, x, linear.matrix.cols, &mut targets);
        out
    }

    /// Runs one batch through the model, the next tokens of one conversation
    /// or of several, and adds them to their contexts. Only a batch of one
    /// part may want the output of fewer than all of its rows.
    pub fn forward(&mut self, parts: &mut [Part<'_>], want: Want<'_>) {
        let Worker {
            model,
            kernels,
            pool,
            batch_pool,
            state_end,
            scratch,
            profile,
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
        let Scratch {
            x,
            h,
            attention,
            conv: conv_scratch,
            mamba,
            delta,
            gate,
            up,
            parallel,
            experts,
            per_layer,
            altup: altup_scratch,
            rwkv: rwkv_scratch,
            mla: mla_scratch,
            inkling: inkling_scratch,
            acts,
            rope,
        } = scratch;

        // The rows whose output is wanted are the last ones of the batch.
        let wanted = match want {
            Want::Rows(_) | Want::Logits(_) | Want::Hidden(_) => 0..count,
            Want::Last(_) => count - 1..count,
            Want::State => count..count,
        };
        let (d, eps) = (config.n_embd, config.norm_eps);

        // Token embeddings start the hidden state.
        let tokens = parts.iter().flat_map(|part| part.tokens);
        for (row, &token) in x.chunks_exact_mut(d).zip(tokens) {
            read_row(map, &weights.token_embd, token as usize, row);
            if config.embedding_scale != 1.0 {
                row.iter_mut()
                    .for_each(|value| *value *= config.embedding_scale);
            }
            if let Some((weight, bias)) = &weights.embd_norm {
                rwkv::layer_norm(row, weight, bias, eps);
            }
        }
        if let Some(positions) = &weights.positions {
            let own = &mut h[..d];
            for (index, row) in x.chunks_exact_mut(d).take(count).enumerate() {
                let position = part_of(parts, index).position(index);
                read_row(map, positions, position, own);
                for (value, learned) in row.iter_mut().zip(own.iter()) {
                    *value += learned;
                }
            }
        }
        rope.clear();
        for part in parts.iter_mut() {
            rope.fill(part.first_position, part.rows.len());
            let end = part.first_position + part.rows.len();
            part.context.kv.reserve(end);
        }
        let mut pass = Pass {
            engine: Engine {
                kernels,
                pool,
                map,
                adapters: model.adapters(),
            },
            config,
            weights,
            rope,
            parts,
            acts,
            profile,
            count,
        };
        if let Some(inputs) = &weights.per_layer_inputs {
            pass.per_layer_inputs(inputs, &x[..count * d], per_layer);
        }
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

        let state_end = *state_end;
        // So do Gemma 3n's, which are kept in the usual place.
        let mut blocks = &weights.layers[..];
        if let Some(altup) = &weights.altup {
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
        for (index, (layer, spec)) in blocks.iter().zip(&config.layers).enumerate() {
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
            if let MixerWeights::Rwkv(_) = &layer.mixer {
                let rows = run.active.start * d..run.active.end * d;
                pass.rwkv_block(&run, layer, x, h, rwkv_scratch, gate);
                pass.steer(index, &mut x[rows]);
                continue;
            }

            let n_active = run.active.len();
            if !matches!(layer.mixer, MixerWeights::None) {
                // The mixer: attention or a convolution over positions.
                let rows = run.inputs.start * d..run.inputs.end * d;
                let (source, out) = (&x[rows.clone()], &mut h[rows]);
                match &layer.attn_norm {
                    Some(norm) => normalize_rows(kernels, pool, config, source, norm, out),
                    None => out.copy_from_slice(source),
                }
                // Side by side with the mixer, the feed-forward network
                // reads the same, or the block's input behind a norm of its
                // own. A Mamba block beside the mixer reads the same.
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
                pass.lap(Phase::Norm);
                match &layer.mixer {
                    MixerWeights::Attention(weights) => pass.attention(&run, weights, h, attention),
                    MixerWeights::ShortConv(weights) => {
                        pass.short_conv(&run, weights, h, conv_scratch)
                    }
                    MixerWeights::Mamba(weights) => pass.mamba(&run, weights, h, mamba),
                    MixerWeights::Delta(weights) => pass.delta_net(&run, weights, h, delta),
                    MixerWeights::Rwkv(_) => unreachable!("RWKV blocks took their own path"),
                    MixerWeights::None => unreachable!("checked above"),
                    MixerWeights::Mla(weights) => {
                        pass.latent_attention(&run, weights, h, attention, mla_scratch)
                    }
                }
                if let Some(weights) = &layer.beside {
                    pass.mamba(&run, weights, parallel, mamba);
                    for (value, other) in h[..n_active * d].iter_mut().zip(parallel.iter()) {
                        *value += other;
                    }
                }
            }
            if n_active == 0 {
                continue;
            }
            let x_active = &mut x[run.active.start * d..run.active.end * d];
            let h_active = &mut h[..n_active * d];
            if !matches!(layer.mixer, MixerWeights::None) {
                add_residual(
                    (kernels, pool),
                    x_active,
                    h_active,
                    layer.attn_post_norm.as_deref(),
                    d,
                    eps,
                    config.residual_scale,
                );
            }
            // Mamba blocks are their mixer alone.
            if let FeedForward::None = layer.ffn {
                pass.steer(index, x_active);
                pass.lap(Phase::Norm);
                continue;
            }

            // Feed-forward: a network, or a mixture of them.
            match &layer.ffn_norm {
                _ if config.parallel => h_active.copy_from_slice(&parallel[..n_active * d]),
                Some(norm) => normalize_rows(kernels, pool, config, x_active, norm, h_active),
                None => h_active.copy_from_slice(x_active),
            }
            pass.lap(Phase::Norm);
            match &layer.ffn {
                FeedForward::Dense(dense) => pass.dense(dense, spec, h_active, gate, up),
                FeedForward::Experts(weights) => {
                    pass.experts(weights, spec, h_active, (gate, up), experts)
                }
                FeedForward::None => unreachable!("Mamba blocks skip the feed-forward network"),
                FeedForward::ChannelMix(_) => unreachable!("RWKV blocks took their own path"),
            }
            add_residual(
                (kernels, pool),
                x_active,
                h_active,
                layer.ffn_post_norm.as_deref(),
                d,
                eps,
                config.residual_scale,
            );

            if let Some(weights) = &layer.per_layer {
                pass.per_layer_update(&run, weights, x_active, h_active, per_layer);
            }
            if let Some(scale) = layer.output_scale {
                x_active.iter_mut().for_each(|value| *value *= scale);
            }
            pass.steer(index, x_active);
            pass.lap(Phase::Norm);
        }
        for part in pass.parts.iter_mut() {
            part.context.advance(part.tokens);
        }

        let n_vocab = config.n_vocab;
        match want {
            Want::State => {}
            Want::Last(out) => pass.logits(x, h, wanted, out),
            Want::Rows(out) => pass.logits(x, h, wanted, &mut out[..count * n_vocab]),
            Want::Hidden(each) => {
                for (row, hidden) in x.chunks_exact(d).take(count).enumerate() {
                    let out = &mut h[..d];
                    normalize(kernels, config, hidden, &weights.output_norm, out);
                    each(row, out);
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

    /// Writes the logits of `rows` of the hidden state `x` to `out`. `h` is
    /// scratch.
    fn logits(&mut self, x: &[f32], h: &mut [f32], rows: Range<usize>, out: &mut [f32]) {
        let (config, weights, kernels) = (self.config, self.weights, self.engine.kernels);
        let d = config.n_embd;
        let normalized = &mut h[..rows.len() * d];
        let inputs = x[rows.start * d..rows.end * d].chunks_exact(d);
        for (row, normalized) in inputs.zip(normalized.chunks_exact_mut(d)) {
            normalize(kernels, config, row, &weights.output_norm, normalized);
        }
        self.multiply(
            normalized,
            d,
            &mut [Target::new(&weights.output, &mut *out)],
        );
        let (scale, cap) = (1.0 / config.logit_scale, config.logit_softcap);
        if scale != 1.0 || cap > 0.0 {
            // A vocabulary of 262,144 is worth the threads' while.
            let len = out.len();
            let logits = SharedOutput(out.as_mut_ptr());
            self.engine.pool.ranges(len, 16 * 1024, &|range| {
                // SAFETY: the ranges are disjoint and lie inside `out`.
                let logits = unsafe { logits.slice(range.start, range.len()) };
                if scale != 1.0 {
                    logits.iter_mut().for_each(|logit| *logit *= scale);
                }
                if cap > 0.0 {
                    let soft = |logit: f32| cap * tanh_approx(logit / cap);
                    logits.iter_mut().for_each(|logit| *logit = soft(*logit));
                }
            });
        }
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
        let d = self.config.n_embd;
        let rows = |range: &Range<usize>| &h[range.start * d..range.end * d];
        if run.inputs == run.active {
            kept.append(&mut queried);
            self.multiply(rows(&run.inputs), d, &mut kept);
        } else {
            self.multiply(rows(&run.inputs), d, &mut kept);
            self.multiply(rows(&run.active), d, &mut queried);
        }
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
        let (d, eps) = (config.n_embd, config.norm_eps);
        let (q_dim, kv_dim, head_dim) = (spec.q_dim(), spec.kv_dim(), spec.head_dim);
        let (count, n_active) = (self.count, run.active.len());
        // One gate per head, or per output from the query projection.
        let n_gates = match &w.gate {
            Some(gate) => gate.rows,
            None => w.q.rows - q_dim,
        };
        let q = &mut s.q[..n_active * w.q.rows];
        let k = &mut s.k[..count * kv_dim];
        let v = &mut s.v[..count * kv_dim];
        let gates = &mut s.gates[..n_active * n_gates];

        // Keys and values for every row the cache needs. Queries and gates
        // for the active rows only.
        let mut kept = Vec::with_capacity(4);
        if let Some((wk, wv)) = &w.kv {
            kept.push(Target::new(wk, &mut *k));
            if let Some(wv) = wv {
                kept.push(Target::new(wv, &mut *v));
            }
        }
        let mut queried = Vec::with_capacity(4);
        queried.push(Target::new(&w.q, &mut *q));
        if let Some(wg) = &w.gate {
            queried.push(Target::new(wg, &mut *gates));
        }
        self.project(h, run, kept, queried);
        if w.q.rows > q_dim {
            split_gates(q, gates, q_dim, head_dim);
        }
        let q = &mut q[..n_active * q_dim];
        self.lap(Phase::Project);

        // Queries and keys are clamped, normalized over all heads or per
        // head, and rotated by position.
        let clamp = |values: &mut [f32]| {
            if config.clamp_qkv > 0.0 {
                let limit = config.clamp_qkv;
                values.iter_mut().for_each(|v| *v = v.clamp(-limit, limit));
            }
        };
        let prepare = |row: &mut [f32], norm: &Option<Vec<f32>>, angles: &[f32]| {
            clamp(row);
            if let Some(weight) = whole_norm(norm, head_dim) {
                rms_norm_in_place(kernels, row, weight, eps);
            }
            let weight = head_norm(norm, head_dim);
            for head in row.chunks_exact_mut(head_dim) {
                if let Some(weight) = weight.filter(|_| !config.norm_after_rotation) {
                    rms_norm_in_place(kernels, head, weight, eps);
                }
                rotate(&mut head[..spec.rope_dims], angles, config.rope);
                if let Some(weight) = weight.filter(|_| config.norm_after_rotation) {
                    rms_norm_in_place(kernels, head, weight, eps);
                }
            }
        };
        if let Some((_, wv)) = &w.kv {
            if wv.is_none() {
                v.copy_from_slice(k);
            }
            for part in self.parts.iter_mut() {
                for token in part.rows.clone() {
                    let columns = token * kv_dim..(token + 1) * kv_dim;
                    let (key, value) = (&mut k[columns.clone()], &mut v[columns]);
                    prepare(key, &w.k_norm, rope.row(run.index, token));
                    clamp(value);
                    if config.value_norm {
                        for head in value.chunks_exact_mut(head_dim) {
                            rms_norm_unit(kernels, head, eps);
                        }
                    }
                    let position = part.position(token);
                    part.context.kv.write(run.index, position, key, value);
                }
            }
        }
        for (row, token) in q.chunks_exact_mut(q_dim).zip(run.active.clone()) {
            prepare(row, &w.q_norm, rope.row(run.index, token));
            let still = !config.chunked || spec.rope_dims == 0;
            if let Some(temperature) = config.temperature.filter(|_| still) {
                let scale = temperature.at(part_of(self.parts, token).position(token));
                row.iter_mut().for_each(|value| *value *= scale);
            }
        }
        self.lap(Phase::Rotate);
        if n_active == 0 {
            return;
        }

        // A layer without a cache of its own reads an earlier layer's.
        let out = &mut s.attended[..n_active * q_dim];
        let query = Query {
            q,
            first_row: run.active.start,
            causal: config.causal,
            window: spec.window,
            chunked: config.chunked,
            softcap: config.attention_softcap,
            sinks: w.sinks.as_deref(),
            bias: None,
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

        // The output is scaled by the sigmoid of its gates, one per element
        // or one per head.
        if n_gates == q_dim {
            for (value, &gate) in out.iter_mut().zip(gates.iter()) {
                *value /= 1.0 + exp_approx(-gate);
            }
        } else if n_gates > 0 {
            for (row, gates) in out.chunks_exact_mut(q_dim).zip(gates.chunks_exact(n_gates)) {
                for (head, &gate) in row.chunks_exact_mut(head_dim).zip(gates) {
                    let scale = 1.0 / (1.0 + (-gate).exp());
                    head.iter_mut().for_each(|value| *value *= scale);
                }
            }
        }
        if let Some(gain) = &w.sub_norm {
            for row in out.chunks_exact_mut(q_dim) {
                rms_norm_in_place(kernels, row, gain, eps);
            }
        }
        self.multiply(
            out,
            q_dim,
            &mut [Target::new(&w.out, &mut h[..n_active * d])],
        );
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
                for (tap, weights) in w.kernel.chunks_exact(d).enumerate() {
                    let from = token - tokens.start + tap;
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
        self.lap(Phase::Activation);
        self.multiply(gate, n_ff, &mut [Target::new(&w.down, h)]);
        self.lap(Phase::FeedForwardDown);
    }

    /// A mixture of experts on the rows of `h`, which it replaces with its
    /// output. The router picks a few experts for each row, and the row's
    /// output is their outputs summed with the router's weights.
    ///
    /// The rows are sorted by expert, so each expert multiplies all of its
    /// rows at once, and every expert in use runs in the same multiply. A
    /// generated token wakes the threads twice per layer, not twice per
    /// expert. `dense` holds the buffers of a shared expert.
    fn experts(
        &mut self,
        w: &Experts,
        spec: &LayerSpec,
        h: &mut [f32],
        dense: (&mut [f32], &mut [f32]),
        s: &mut ExpertScratch,
    ) {
        let config = self.config;
        let routing = config.routing.expect("a model with experts has routing");
        let kernels = self.engine.kernels;
        let (d, n_ff, used) = (config.n_embd, spec.n_ff_expert, routing.used);
        let rows = h.len() / d;
        let total = rows * used;

        // The router's scores, and each row's choice of experts.
        let scores = &mut s.scores[..rows * routing.count];
        self.multiply(h, d, &mut [Target::new(&w.router, &mut *scores)]);
        s.chosen.clear();
        for row in scores.chunks_exact_mut(routing.count) {
            choose(
                kernels,
                &routing,
                w.choice_bias.as_deref(),
                row,
                &mut s.taken,
                &mut s.chosen,
            );
        }

        // Sort the pairs of row and expert by expert.
        s.starts.clear();
        s.starts.resize(routing.count + 1, 0);
        for &(expert, _) in &s.chosen {
            s.starts[expert + 1] += 1;
        }
        for expert in 0..routing.count {
            s.starts[expert + 1] += s.starts[expert];
        }
        s.next.clear();
        s.next.extend_from_slice(&s.starts[..routing.count]);
        s.pairs.clear();
        s.pairs.resize(total, (0, 0.0));
        for (index, &(expert, weight)) in s.chosen.iter().enumerate() {
            s.pairs[s.next[expert]] = (index / used, weight);
            s.next[expert] += 1;
        }
        s.groups.clear();
        s.linears.clear();
        s.group_experts.clear();
        for expert in 0..routing.count {
            let group = s.starts[expert]..s.starts[expert + 1];
            if !group.is_empty() {
                s.groups.push(group);
                s.group_experts.push(expert);
                s.linears.extend(w.gate.map(|gate| gate.expert(expert)));
                s.linears
                    .extend([w.up.expert(expert), w.down.expert(expert)]);
            }
        }
        let inputs = &mut s.inputs[..total * d];
        for (input, (row, weight)) in inputs.chunks_exact_mut(d).zip(&mut s.pairs) {
            input.copy_from_slice(&h[*row * d..(*row + 1) * d]);
            if routing.weigh_inputs {
                input.iter_mut().for_each(|value| *value *= *weight);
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
        self.multiply(inputs, d, &mut targets);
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
        apply_gate(kernels, self.engine.pool, config.activation, gate, up);
        self.lap(Phase::Activation);

        // Every expert's down projection, each on its own rows.
        let out = &mut s.out[..total * d];
        let mut targets = Vec::with_capacity(s.groups.len());
        let mut rest = &mut *out;
        for (group, maps) in s.groups.iter().zip(s.linears.chunks_exact(maps_each)) {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(group.len() * d);
            rest = tail;
            targets.push(Target {
                linear: &maps[maps_each - 1],
                out: part,
                inputs: Some(group.clone()),
            });
        }
        self.multiply(gate, n_ff, &mut targets);
        drop(targets);
        scale_experts(down_scale.as_deref(), &s.groups, &s.group_experts, d, out);
        if let Some([_, _, down_bias]) = &w.biases {
            let map = self.engine.map;
            add_expert_biases(
                map,
                down_bias,
                &s.groups,
                &s.group_experts,
                d,
                out,
                &mut s.bias,
            );
        }
        self.lap(Phase::FeedForwardDown);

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
                for (row, &g) in h.chunks_exact_mut(d).zip(gates.iter()) {
                    row.iter_mut().for_each(|value| *value *= g);
                }
            }
            None => h.fill(0.0),
        }
        for (output, &(row, weight)) in out.chunks_exact(d).zip(&s.pairs) {
            for (value, x) in h[row * d..(row + 1) * d].iter_mut().zip(output) {
                *value += weight * x;
            }
        }
    }

    /// Gemma 4's per-layer inputs for each token: its own row of the
    /// per-layer embeddings, plus a projection of its main embedding that
    /// is normalized layer by layer.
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
            read_row(self.engine.map, &w.token_embd, token as usize, &mut s.row);
            for (input, embedded) in row.chunks_exact_mut(per).zip(s.row.chunks_exact(per)) {
                input
                    .iter_mut()
                    .for_each(|value| *value *= projection_scale);
                rms_norm_in_place(self.engine.kernels, input, &w.proj_norm, config.norm_eps);
                for (value, embedded) in input.iter_mut().zip(embedded) {
                    *value =
                        (*value + embedded * embedding_scale) * std::f32::consts::FRAC_1_SQRT_2;
                }
            }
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

/// Picks the experts for one row of router scores, as llama.cpp does. The
/// scores become probabilities, the best `routing.used` of them (after the
/// choice bias) are chosen, and their probabilities become the weights.
fn choose(
    kernels: &Kernels,
    routing: &Routing,
    bias: Option<&[f32]>,
    scores: &mut [f32],
    taken: &mut Vec<bool>,
    chosen: &mut Vec<(usize, f32)>,
) {
    match routing.gating {
        Gating::Softmax => kernels.softmax(scores),
        Gating::Sigmoid => scores
            .iter_mut()
            .for_each(|score| *score = 1.0 / (1.0 + (-*score).exp())),
        Gating::SoftmaxChosen => {}
    }
    taken.clear();
    taken.resize(scores.len(), false);
    if routing.groups > 1 {
        keep_best_groups(routing, bias, scores, taken);
    }
    let first = chosen.len();
    for _ in 0..routing.used {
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
        let sum = weights.iter().map(|w| w.1).sum::<f32>().max(6.103_515_6e-5);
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

/// GELU in its exact form, with the error function, by the approximation of
/// Abramowitz and Stegun, which is good to 1.5e-7.
pub(super) fn gelu_exact(x: f32) -> f32 {
    let z = (x as f64) / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = (1.0 - poly * (-z * z).exp()).copysign(z);
    (0.5 * x as f64 * (1.0 + erf)) as f32
}

/// Applies the gate of the feed-forward network: `gate = act(gate) * up`.
/// Large batches are split between the threads.
fn apply_gate(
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
            for (g, &mut u) in gate.iter_mut().zip(up) {
                *g = gelu_exact(*g) * u;
            }
        }
        Activation::SwigluOai => swiglu_oai(kernels, gate, up),
        Activation::Situ { beta, linear } => situ(gate, up, beta, linear),
        Activation::ReluSquared => {
            for (g, &mut u) in gate.iter_mut().zip(up) {
                let positive = g.max(0.0);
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
fn normalize_rows(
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

/// The queries of one attention call.
struct Query<'a> {
    /// One row per token, all heads side by side.
    q: &'a [f32],
    /// The row of the batch that the first one belongs to.
    first_row: usize,
    /// Tokens only attend to earlier ones. Otherwise they attend to all of
    /// the batch, which is the whole input (embedding models).
    causal: bool,
    /// How many positions a token may look back, itself included, or both
    /// ways. Zero for no limit.
    window: usize,
    /// A window is the part of the context that the position falls in.
    chunked: bool,
    /// Soft cap on the scores, `cap * tanh(score / cap)`. Zero for none.
    softcap: f32,
    /// Each query head's sink score, when the model has them.
    sinks: Option<&'a [f32]>,
    /// A bias on each score from the distance between the positions
    /// (Inkling).
    bias: Option<RelBias<'a>>,
}

/// Inkling's bias on each score from the distance between the positions.
/// A head's relative query dots with the table's row for the distance, and
/// distances past the table get none. The head's own sink score is taken
/// off every score, which makes it a sink next to the zero sink the query
/// adds. None of it is scaled: llama.cpp adds it to the mask, which joins
/// the scores after their scale.
struct RelBias<'a> {
    /// Relative queries: one row per token, `len` floats per head, the
    /// heads side by side.
    queries: &'a [f32],
    /// Each token's sink score per head.
    sinks: &'a [f32],
    /// `len` weights per distance.
    table: &'a [f32],
    len: usize,
}

/// Computes attention for every token and head of `query`, reading the
/// keys and values of cache layer `layer`.
///
/// For one head: score every visible position by the dot product of the
/// query with that position's key, turn the scores into weights with a
/// softmax, and sum the positions' values with those weights.
///
/// The unit of work is one token and one key/value head. Query heads that
/// share that head are handled together, so its keys and values are read
/// from memory once instead of once per query head. Where that leaves
/// threads without work, as one token does in a model with one key/value
/// head, the query heads are split between them.
fn attend(
    engine: &Engine<'_>,
    parts: &[Part<'_>],
    layer: usize,
    spec: &LayerSpec,
    query: &Query<'_>,
    slots: &Slots,
    out: &mut [f32],
) {
    let kernels = engine.kernels;
    let (head_dim, q_dim, n_kv) = (spec.head_dim, spec.q_dim(), spec.n_head_kv);
    let shared = spec.n_head / n_kv;
    let groups = query.q.len() / q_dim * n_kv;
    // Two query heads at least, since a pair costs little more than one.
    let pieces = (engine.pool.threads() / groups.max(1)).clamp(1, shared.div_ceil(2));
    let per_piece = shared.div_ceil(pieces);
    let pieces = shared.div_ceil(per_piece);
    let units = groups * pieces;
    let output = SharedOutput(out.as_mut_ptr());

    let unit = |index: usize, slot: usize| {
        let (index, piece) = (index / pieces, index % pieces);
        let (token, kv_head) = (index / n_kv, index % n_kv);
        // The query heads of this unit, among the ones that share the head.
        let heads = piece * per_piece..shared.min((piece + 1) * per_piece);
        let group_dim = heads.len() * head_dim;
        let row = query.first_row + token;
        let part = part_of(parts, row);
        let (kv, position) = (&part.context.kv, part.position(row));
        let total = part.first_position + part.rows.len();
        let (first, end) = match query.window {
            0 if query.causal => (0, position + 1),
            0 => (0, total),
            window if query.chunked => (position / window * window, position + 1),
            window if query.causal => ((position + 1).saturating_sub(window), position + 1),
            // Half the window on each side.
            window => (
                position.saturating_sub(window / 2),
                (position + window / 2 + 1).min(total),
            ),
        };
        let visible = end - first;
        // Each head's scores, with room for its sink at the end.
        let stride = visible + usize::from(query.sinks.is_some());
        // The query heads that read one key/value head sit side by side.
        let first_head = kv_head * shared + heads.start;
        let group = token * q_dim + first_head * head_dim;

        // SAFETY: this thread is the only user of its slot, and this unit
        // the only writer of its slice of the output.
        let (scores, scaled) = unsafe { &mut *slots.0[slot].get() };
        let out = unsafe { output.slice(group, group_dim) };

        // Scaling the queries once is cheaper than scaling every score.
        scaled.clear();
        scaled.extend(
            query.q[group..group + group_dim]
                .iter()
                .map(|value| value * spec.attention_scale),
        );
        scores.clear();
        scores.resize(heads.len() * stride, 0.0);

        kv.for_each_run(layer, kv_head, first, end, |run_first, keys, _| {
            kernels.dot_rows_any(
                scaled,
                keys,
                head_dim,
                &mut scores[run_first - first..],
                stride,
            );
        });
        for (head, head_scores) in scores.chunks_exact_mut(stride).enumerate() {
            if let Some(bias) = &query.bias {
                let len = bias.len;
                let extent = bias.table.len() / len;
                let at = token * spec.n_head + first_head + head;
                let relative = &bias.queries[at * len..(at + 1) * len];
                let sink = bias.sinks[at];
                for (index, score) in head_scores[..visible].iter_mut().enumerate() {
                    let distance = position - (first + index);
                    let shift = if distance < extent {
                        let row = &bias.table[distance * len..(distance + 1) * len];
                        row.iter().zip(relative).map(|(a, b)| a * b).sum::<f32>()
                    } else {
                        0.0
                    };
                    *score += shift - sink;
                }
            }
            if query.softcap > 0.0 {
                let cap = query.softcap;
                head_scores[..visible]
                    .iter_mut()
                    .for_each(|score| *score = cap * tanh_approx(*score / cap));
            }
            // A sink joins the softmax as one more score. Its weight is
            // never used, so the others add up to less than one.
            if let Some(sinks) = query.sinks {
                head_scores[visible] = sinks[first_head + head];
            }
            kernels.softmax(head_scores);
        }
        out.fill(0.0);
        kv.for_each_run(layer, kv_head, first, end, |run_first, _, values| {
            kernels.mix_rows_any(&scores[run_first - first..], values, head_dim, out, stride);
        });
    };

    // A unit reads about two floats per visible position and head element.
    let longest = parts
        .iter()
        .map(|part| part.first_position + part.rows.len());
    let visible = longest.max().unwrap_or(0);
    let visible = if query.window > 0 {
        visible.min(query.window)
    } else {
        visible
    };
    let work_per_unit = 2 * visible * per_piece * head_dim;
    if units * work_per_unit <= INLINE_ATTENTION_WORK {
        (0..units).for_each(|index| unit(index, 0));
    } else {
        engine.pool.run_slotted(units, &unit);
    }
}
