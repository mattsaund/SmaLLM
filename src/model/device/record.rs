//! The layers of a model as a program.
//!
//! A batch of a few rows is how tokens are generated, and the time of a
//! token on a small model is mostly that of the steps that wait for each
//! other. So it is recorded with as few of them as there can be, five for a
//! usual layer:
//!
//! 1. The query, key and value projections of the hidden state. The norm
//!    before them is taken apart: the gains were applied by what wrote the
//!    hidden state, and what the norm scales by is computed at the same time
//!    as the projections, and applied by whatever reads those.
//! 2. Attention, with the rotation, the norms and the cache.
//! 3. The output projection, which adds to the hidden state.
//! 4. The gate and up projections, with their norm as in 1.
//! 5. The down projection, which applies the activation to its inputs and
//!    adds to the hidden state.
//!
//! A larger batch is how prompts are read. There the arithmetic decides, and
//! the parts are steps of their own. On a device with matrix units, all that
//! those read and write is tiles of half floats (`tiles.glsl`). Of the last
//! layer, only the rows that are wanted are computed, as a few rows are.

use std::ops::Range;

use super::load::{DeviceMatrix, Loaded, Weights};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Program, Push, Span};
use crate::model::config::{Activation, Config, LayerSpec, Rope, Temperature};

/// The most rows that the kernel for few vectors takes.
pub const FEW: usize = 8;

/// Ranges of columns that a matrix is split into at most.
pub const RANGES: usize = 4;

/// A norm in device memory.
#[derive(Clone, Copy)]
pub struct DeviceNorm {
    pub gain: Option<Loaded>,
    pub bias: Option<Loaded>,
}

/// What a norm of queries or keys is of.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// Each head, with the same gains.
    Head,
    /// Each head, with gains of its own.
    OwnGains,
    /// All heads together.
    Row,
}

/// An attention block.
pub struct DeviceAttention {
    pub q: Loaded,
    /// Keys and values. A layer that reads another layer's cache has none.
    pub kv: Option<(Loaded, Option<Loaded>)>,
    pub q_norm: Option<(Loaded, NormKind)>,
    pub k_norm: Option<(Loaded, NormKind)>,
    pub gate: Option<Loaded>,
    pub sinks: Option<Loaded>,
    pub out: Loaded,
}

/// A feed-forward network.
pub struct DeviceDense {
    pub gate: Option<Loaded>,
    pub up: Loaded,
    pub down: Loaded,
}

/// A block.
pub struct DeviceLayer {
    /// Its number in the model.
    pub index: usize,
    pub spec: LayerSpec,
    /// Which of the batch's rotary tables it reads.
    pub rope_kind: usize,
    pub attn_norm: Option<DeviceNorm>,
    pub attention: DeviceAttention,
    pub attn_post_norm: Option<Loaded>,
    pub ffn_norm: Option<DeviceNorm>,
    pub ffn: DeviceDense,
    pub ffn_post_norm: Option<Loaded>,
    /// The gains of the two norms, where a few rows take them apart.
    pub attn_apart: Option<Loaded>,
    pub ffn_apart: Option<Loaded>,
}

/// The end of the model.
pub struct DeviceOutput {
    pub norm: DeviceNorm,
    pub matrix: Loaded,
}

/// What makes embeddings: the rows of a matrix, times a factor.
pub struct DeviceEmbedding {
    pub matrix: Loaded,
    pub scale: f32,
}

/// The part of a model that a device runs.
pub struct DeviceModel {
    pub config: Config,
    pub layers: Vec<DeviceLayer>,
    /// `None` when the first layer reads what the CPU writes.
    pub embedding: Option<DeviceEmbedding>,
    /// `None` when other layers follow elsewhere.
    pub output: Option<DeviceOutput>,
    pub weights: Weights,
    /// One past the last block that keeps something for later tokens.
    pub state_end: usize,
}

/// Buffers for a batch, in device memory. Rows are padded to whole groups.
#[derive(Clone, Copy, Default)]
pub struct Scratch {
    pub x: Span,
    /// A few rows of the hidden state times the gains of the next norm.
    pub gained: Span,
    pub h: Span,
    /// The normalized hidden state of a few rows out of many.
    pub last: Span,
    pub update: Span,
    /// The input of a network beside attention that has a norm of its own.
    pub beside: Span,
    /// What norms scale rows by: before attention, before the feed-forward
    /// network, and of queries and keys.
    pub scales: [Span; 4],
    pub q: Span,
    pub k: Span,
    pub v: Span,
    pub gates: Span,
    /// The queries of many rows, as attention takes them.
    pub query: Span,
    pub attended: Span,
    pub gate: Span,
    pub up: Span,
    pub act: Span,
    /// What the CPU writes for a batch: where rows stand, their tokens, and
    /// the rotary tables, one after another.
    pub rows: Span,
    pub tokens: Span,
    pub rope: Span,
    /// What comes out, and where it is copied for the CPU to read.
    pub output: Span,
    pub seen: Span,
}

/// Width of a row of `width` floats with its padding.
pub fn padded(width: usize) -> usize {
    width.next_multiple_of(32)
}

/// How many vectors a workgroup with matrix units takes, of `count` ones.
fn across(count: usize) -> usize {
    match count {
        ..=64 => 64,
        65..=128 => 128,
        _ => 256,
    }
}

/// Floats that tiles of `count` rows take, with room for the rows of whole
/// workgroups.
fn tiles(count: usize, width: usize) -> usize {
    count.next_multiple_of(across(count)) * width / 2
}

/// What a program gives.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Wanted {
    /// Nothing but what later tokens need.
    State,
    /// Logits of some rows, up to [`FEW`].
    Logits(Range<usize>),
    /// The final hidden state of every row, normalized.
    Hidden,
    /// The hidden state of every row for layers elsewhere, or for later.
    Through,
    Kept,
}

impl Wanted {
    /// The rows that are wanted, of `count` ones.
    pub fn rows(&self, count: usize) -> Range<usize> {
        match self {
            Wanted::State => 0..0,
            Wanted::Logits(rows) => rows.clone(),
            Wanted::Hidden | Wanted::Through | Wanted::Kept => 0..count,
        }
    }
}

/// What a program is for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub rows: usize,
    /// No two rows are of the same conversation.
    pub single: bool,
    /// All rows are of the same conversation.
    pub whole: bool,
    /// Whether the layers run. Otherwise what an earlier program left goes
    /// through the output.
    pub layers: bool,
    pub wanted: Wanted,
}

/// Bytes of the arguments of an attention dispatch that few models need.
const RARE: usize = 48;

/// Records programs.
pub struct Recorder<'a> {
    pub model: &'a DeviceModel,
    pub scratch: &'a Scratch,
    /// Invocations of a subgroup, whether the device has matrix units, and
    /// how many workgroups it runs at once.
    pub subgroup: u32,
    pub matrices: bool,
    pub at_once: usize,
    pub most_across: usize,
    pub rows_at_once: u32,
    pub fused_activation: usize,
    /// Whether the CPU reads results where the shaders write them.
    pub unified: bool,
    /// Pieces that the logits of one row are computed and copied in.
    pub pieces: usize,
    /// Where each rotary table starts in the scratch buffer, in floats.
    pub rope_starts: &'a [usize],
    /// Memory for arguments, and what is in it so far.
    pub arguments: Span,
    pub argument_bytes: Vec<u8>,
    pub program: Program,
    /// What the hidden state still has to be added.
    pub pending: Option<Pending>,
}

/// A block's output that has not joined the hidden state. The next norm adds
/// it on the way.
pub struct Pending {
    rows: Range<usize>,
    post_norm: Option<Loaded>,
    parts: Parts,
}

/// The results of a matrix whose columns were split into ranges.
#[derive(Clone, Copy)]
struct Parts {
    ranges: usize,
    /// Groups of four elements from one range's results to the next one's.
    region: usize,
}

/// What a matrix is multiplied by.
#[derive(Clone, Copy)]
enum Input {
    Plain(Span),
    /// The activation of gates and up projections, both scaled by what is in
    /// the last span, if there is one.
    Gated {
        gate: Span,
        up: Option<Span>,
        scales: Option<Span>,
        activation: Activation,
    },
}

impl Input {
    /// The part of the rows that `rows` are, of rows that are `d` wide.
    fn rows(self, rows: Range<usize>, d: usize) -> Input {
        let cut = |span: Span| span.floats(rows.start * d, rows.len() * d);
        match self {
            Input::Plain(span) => Input::Plain(cut(span)),
            Input::Gated { .. } => unreachable!("only hidden states are cut"),
        }
    }
}

/// Where a product goes.
#[derive(Clone, Copy)]
enum Output {
    Write(Span),
    /// Added to what is there, times a factor. The result is stored again
    /// times the gains of the next norm, where that norm is taken apart.
    Add(Span, f32, Option<Span>),
    /// Multiplied by a factor and softly capped.
    Logits(Span, f32, f32),
}

/// The number of an activation in the shaders, and its parameters.
fn activation_code(activation: Activation) -> (u32, [f32; 4]) {
    match activation {
        Activation::Silu => (0, [0.0; 4]),
        Activation::Gelu => (1, [0.0; 4]),
        Activation::GeluExact => (2, [0.0; 4]),
        Activation::SwigluOai => (3, [0.0; 4]),
        Activation::Situ { beta, linear } => (4, [beta, linear, 0.0, 0.0]),
        Activation::ReluSquared => (5, [0.0; 4]),
        Activation::SiluClamped { gate, up } => (7, [gate, up, 0.0, 0.0]),
        Activation::Relu => (8, [0.0; 4]),
        Activation::Xielu {
            alpha_n,
            alpha_p,
            beta,
            eps,
        } => (6, [alpha_n, alpha_p, beta, eps]),
    }
}

/// How attention is computed.
#[derive(Clone, Copy)]
enum Route {
    /// A few rows, whose own keys and values come straight from their
    /// projections. No two of them may be of the same conversation.
    Fused { single: bool },
    /// A few rows. The keys and values may be those of many, as tiles.
    Few { tiled: bool },
    /// Many rows, whether of one conversation or not. Everything is tiles.
    Many { whole: bool },
}

/// Flags of the attention shaders, as `heads.glsl` numbers them.
mod flag {
    pub const PAIRS: u32 = 1;
    pub const FUSED: u32 = 2;
    pub const HEAD_NORM: u32 = 4;
    pub const ROW_NORM: u32 = 8;
    pub const NORM_AFTER: u32 = 16;
    pub const VALUE_NORM: u32 = 32;
    pub const SCALED: u32 = 64;
    pub const CLAMP: u32 = 128;
    pub const SOFTCAP: u32 = 256;
    pub const SINKS: u32 = 512;
    pub const HEAD_GATES: u32 = 1024;
    pub const GATES: u32 = 2048;
    pub const BOTH_WAYS: u32 = 4096;
    pub const CHUNKED: u32 = 8192;
    pub const TEMPERATURE: u32 = 16384;
    pub const HALVES: u32 = 32768;
    pub const TILED: u32 = 65536;
    pub const OWN_GAINS: u32 = 131072;
}

impl Recorder<'_> {
    /// Records a whole pass.
    pub fn pass(&mut self, shape: &Shape) {
        if shape.layers {
            self.layers(shape);
        }
        let model = self.model;
        let rows = shape.wanted.rows(shape.rows);
        if rows.is_empty() {
            return;
        }
        let d = padded(model.config.n_embd);
        let count = rows.len();
        match (&shape.wanted, &model.output) {
            (Wanted::State | Wanted::Kept, _) => {}
            (Wanted::Through, _) => {
                let x = self.scratch.x.floats(0, count * d);
                if !self.unified {
                    self.program.copy_out(x, self.scratch.seen);
                }
            }
            (Wanted::Hidden, Some(output)) => {
                let out = self.scratch.output.floats(0, count * d);
                self.norm(&output.norm, rows, out, d);
                self.program.copy_out(out, self.scratch.seen);
            }
            (Wanted::Logits(_), Some(output)) => {
                let h = match self.matrices {
                    true => self.scratch.last,
                    false => self.scratch.h,
                };
                self.norm(&output.norm, rows, h, d);
                self.logits(output, h, count);
            }
            (Wanted::Hidden | Wanted::Logits(_), None) => unreachable!("the output is elsewhere"),
        }
    }

    /// The embeddings, when the device makes them, and the layers.
    fn layers(&mut self, shape: &Shape) {
        if let Some(embedding) = &self.model.embedding {
            self.embed(embedding, shape.rows);
        }
        let many = shape.rows > FEW && self.matrices;
        for layer in &self.model.layers {
            let (inputs, active) = self.rows_of(layer, shape);
            // The wanted rows are all of them, or a few.
            match many && inputs.len() > FEW && (active.is_empty() || active.len() > FEW) {
                true if active.is_empty() => self.layer_of_many(layer, inputs, active, shape),
                true => self.layer_of_many(layer, 0..shape.rows, 0..shape.rows, shape),
                false => self.layer(layer, inputs, active, shape),
            }
        }
        self.add_pending();
    }

    /// The hidden state of `count` rows, from their tokens.
    fn embed(&mut self, embedding: &DeviceEmbedding, count: usize) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let matrix = model.weights.matrix(embedding.matrix);
        let x = scratch.x.floats(0, count * d);
        let mut writes = vec![x];
        let gain = model.first_gain().filter(|_| count <= FEW);
        if gain.is_some() {
            writes.push(scratch.gained.floats(0, count * d));
        }
        let mut constants = [0; CONSTANTS];
        constants[1] = matrix.format as u32;
        constants[2] = gain.is_some().into();
        self.program.dispatch(Dispatch {
            kernel: Kernel::Embed,
            constants,
            push: Push::new()
                .span(&matrix.span)
                .span(&scratch.tokens)
                .span(&x)
                .span(&scratch.gained)
                .span(&gain.map_or(x, |gain| model.weights.span(gain)))
                .u32(model.config.n_embd)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(d)
                .f32(embedding.scale),
            groups: Groups([model.config.n_embd.div_ceil(128) as u32, count as u32, 1]),
            reads: vec![],
            writes,
        });
    }

    /// Logits of the rows that `h` has.
    ///
    /// Shaders write to the system's memory a few bytes at a time, which the
    /// bus does not carry well. So they write to the device's, and that is
    /// copied. On a slow bus, a piece is copied while the next one is
    /// computed.
    fn logits(&mut self, output: &DeviceOutput, h: Span, count: usize) {
        let (model, config) = (self.model, &self.model.config);
        let matrix = model.weights.matrix(output.matrix);
        let (factor, cap) = (1.0 / config.logit_scale, config.logit_softcap);
        let goes = |out: Span| match factor == 1.0 && cap == 0.0 {
            true => Output::Write(out),
            false => Output::Logits(out, factor, cap),
        };
        let out = self.scratch.output.floats(0, count * config.n_vocab);
        let pieces = if count > 1 { 1 } else { self.pieces };
        if pieces == 1 {
            self.multiply(matrix, Input::Plain(h), goes(out), count, config.n_vocab);
            self.program.copy_out(out, self.scratch.seen);
            return;
        }
        let share = matrix.rows.div_ceil(pieces).next_multiple_of(32);
        for first in (0..matrix.rows).step_by(share) {
            let piece = matrix.part(first..(first + share).min(matrix.rows));
            let place = out.floats(first, piece.rows);
            self.multiply(&piece, Input::Plain(h), goes(place), 1, piece.rows);
            let seen = self.scratch.seen.floats(first, piece.rows);
            self.program.copy_out(place, seen);
        }
    }

    /// The rows that a block reads, and those of them that it computes to its
    /// end.
    ///
    /// Before the last block that keeps state, every row matters. From it on,
    /// only the rows that are wanted do, though that block still keeps state
    /// for every row.
    fn rows_of(&self, layer: &DeviceLayer, shape: &Shape) -> (Range<usize>, Range<usize>) {
        let active = match layer.index + 1 < self.model.state_end {
            true => 0..shape.rows,
            false => shape.wanted.rows(shape.rows),
        };
        match layer.spec.owns_kv() {
            true => (0..shape.rows, active),
            false => (active.clone(), active),
        }
    }

    /// A layer whose rows are computed a few at a time. On a device with
    /// matrix units, those make the keys and values all the same when there
    /// are many.
    fn layer(
        &mut self,
        layer: &DeviceLayer,
        inputs: Range<usize>,
        active: Range<usize>,
        shape: &Shape,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let d = padded(config.n_embd);
        if inputs.is_empty() {
            return;
        }
        let few = shape.rows <= FEW;
        let all = layer.spec.owns_kv() && active.len() == shape.rows;
        let route = match self.matrices && inputs.len() > FEW {
            true => Route::Few { tiled: true },
            false if few && all => Route::Fused {
                single: shape.single,
            },
            false => Route::Few { tiled: false },
        };
        match route {
            Route::Few { tiled: true } => {
                let h = scratch.h.floats(0, tiles(inputs.len(), d));
                self.normalize_many(layer.attn_norm.as_ref(), inputs.clone(), h);
            }
            _ => self.add_pending(),
        }
        let count = active.len();
        // A network beside attention reads the hidden state as it was.
        let beside = match (&layer.ffn_norm, config.parallel && count > 0) {
            (Some(norm), true) => {
                let out = scratch.beside.floats(0, count * d);
                self.norm(norm, active.clone(), out, d);
                Some(Input::Plain(out))
            }
            _ => None,
        };
        let read = self.attention(layer, &inputs, &active, few, route);
        if active.is_empty() {
            return;
        }

        // The feed-forward network.
        let (input, scales) = match (&layer.ffn_norm, beside) {
            (_, Some(beside)) => (beside, None),
            (Some(norm), None) => {
                let apart = few && layer.ffn_apart.is_some();
                self.normalized(norm, active.clone(), apart, 1)
            }
            // It reads what attention read, or the hidden state as it is.
            (None, None) if config.parallel => (read, None),
            (None, None) => {
                let x = scratch.x.floats(active.start * d, count * d);
                (Input::Plain(x), None)
            }
        };
        self.dense(layer, input, scales, few, active);
    }

    /// The input of a projection behind a norm. Where the norm is taken apart,
    /// what it scales by is the second result.
    fn normalized(
        &mut self,
        norm: &DeviceNorm,
        rows: Range<usize>,
        apart: bool,
        which: usize,
    ) -> (Input, Option<Span>) {
        let config = &self.model.config;
        let d = padded(config.n_embd);
        if !apart {
            // A few rows out of many have a place of their own.
            let h = match rows.len() <= FEW && self.matrices {
                true => self.scratch.last.floats(0, rows.len() * d),
                false => self.scratch.h.floats(rows.start * d, rows.len() * d),
            };
            self.norm(norm, rows, h, d);
            return (Input::Plain(h), None);
        }
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        let scales = self.scratch.scales[which].floats(rows.start, rows.len());
        self.reduce(x, scales, config.n_embd, d, rows.len(), false);
        let gained = self.scratch.gained.floats(rows.start * d, rows.len() * d);
        (Input::Plain(gained), Some(scales))
    }

    /// An attention block. Returns what the active rows' projections read.
    fn attention(
        &mut self,
        layer: &DeviceLayer,
        inputs: &Range<usize>,
        active: &Range<usize>,
        few: bool,
        route: Route,
    ) -> Input {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let d = padded(config.n_embd);
        let w = &layer.attention;
        let spec = &layer.spec;
        let (q_dim, kv_dim) = (padded(spec.q_dim()), padded(spec.kv_dim()));
        let tiled = matches!(route, Route::Few { tiled: true });
        // The rows whose projections are computed a few at a time.
        let own = match tiled {
            true => active,
            false => inputs,
        };
        let apart = few && layer.attn_apart.is_some();
        let (input, scales) = match &layer.attn_norm {
            Some(norm) => self.normalized(norm, own.clone(), apart, 0),
            None => {
                let x = scratch.x.floats(own.start * d, own.len() * d);
                (Input::Plain(x), None)
            }
        };
        let q = scratch.q.floats(0, active.len() * q_dim);
        let (k, v) = self.keys_and_values(inputs.len(), kv_dim, tiled);
        let mut values = v;
        if let Some((wk, wv)) = &w.kv {
            let count = inputs.len();
            let project = |recorder: &mut Self, map: Loaded, out: Span| {
                let matrix = model.weights.matrix(map);
                match tiled {
                    true => {
                        let h = scratch.h.floats(0, tiles(count, d));
                        recorder.many(matrix, h, out, count, kv_dim);
                    }
                    false => recorder.multiply(matrix, input, Output::Write(out), count, kv_dim),
                }
            };
            project(self, *wk, k);
            match wv {
                Some(wv) => project(self, *wv, v),
                // The keys, before their norm and rotation, serve as values.
                None => values = k,
            }
        }
        let count = active.len();
        let input = input.rows(active.start - own.start..active.end - own.start, d);
        if count > 0 {
            let matrix = model.weights.matrix(w.q);
            self.multiply(matrix, input, Output::Write(q), count, q_dim);
            if let Some(gate) = w.gate {
                let matrix = model.weights.matrix(gate);
                let width = padded(matrix.rows);
                let out = scratch.gates.floats(0, count * width);
                self.multiply(matrix, input, Output::Write(out), count, width);
            }
        }
        let attended = scratch.attended.floats(0, count * q_dim);
        self.attend(
            layer,
            &scales,
            (q, k, values),
            attended,
            (inputs, active),
            route,
        );
        if count > 0 {
            // The output projection.
            let x = scratch.x.floats(active.start * d, count * d);
            let matrix = model.weights.matrix(w.out);
            let next = layer.ffn_apart.filter(|_| few);
            let output = Input::Plain(attended);
            self.add_block(
                matrix,
                output,
                layer.attn_post_norm,
                next,
                x,
                active.clone(),
            );
        }
        input
    }

    /// Where the keys and values of `count` rows go. Tiles take half as much.
    fn keys_and_values(&self, count: usize, kv_dim: usize, tiled: bool) -> (Span, Span) {
        let floats = match tiled {
            true => tiles(count, kv_dim),
            false => count * kv_dim,
        };
        (
            self.scratch.k.floats(0, floats),
            self.scratch.v.floats(0, floats),
        )
    }

    /// The steps from projections to what attention puts out: norms over all
    /// heads, the cache, and attention.
    fn attend(
        &mut self,
        layer: &DeviceLayer,
        scales: &Option<Span>,
        (q, k, v): (Span, Span, Span),
        attended: Span,
        (inputs, active): (&Range<usize>, &Range<usize>),
        route: Route,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let spec = &layer.spec;
        let w = &layer.attention;
        let (q_dim, kv_dim) = (padded(spec.q_dim()), padded(spec.kv_dim()));
        let fused = matches!(route, Route::Fused { .. });
        let tiled = matches!(route, Route::Many { .. } | Route::Few { tiled: true });
        let many = matches!(route, Route::Many { .. });

        // Norms over all heads.
        let [_, _, q_scales, k_scales] = scratch.scales;
        if let Some((_, NormKind::Row)) = w.q_norm.filter(|_| !active.is_empty()) {
            self.reduce(q, q_scales, spec.q_dim(), q_dim, active.len(), many);
        }
        if let (Some((_, NormKind::Row)), Some(_)) = (w.k_norm, &w.kv) {
            self.reduce(k, k_scales, spec.kv_dim(), kv_dim, inputs.len(), tiled);
        }

        let mut flags = 0;
        let mut set = |on: bool, flag: u32| flags |= if on { flag } else { 0 };
        set(config.rope == Rope::Pairs, flag::PAIRS);
        set(scales.is_some(), flag::SCALED);
        set(config.clamp_qkv > 0.0, flag::CLAMP);
        set(config.value_norm, flag::VALUE_NORM);
        set(config.norm_after_rotation, flag::NORM_AFTER);
        let norm_flag = |norm: &Option<(Loaded, NormKind)>| match norm {
            Some((_, NormKind::Head)) => flag::HEAD_NORM,
            Some((_, NormKind::OwnGains)) => flag::HEAD_NORM | flag::OWN_GAINS,
            Some((_, NormKind::Row)) => flag::ROW_NORM,
            None => 0,
        };
        let source = spec.kv_source.unwrap_or(layer.index);
        // The cache of a layer stands for itself in what steps depend on.
        let cache = |layer: usize| Span {
            address: (1 << 62) + 16 * layer as u64,
            bytes: 16,
            ..Span::default()
        };
        let constants = |flags: u32| {
            let mut constants = [0; CONSTANTS];
            constants[1] = spec.head_dim as u32;
            constants[2] = spec.rope_dims as u32;
            constants[3] = flags;
            constants
        };
        let mut reads = vec![q, k, v];
        reads.extend(*scales);
        reads.extend([q_scales, k_scales]);
        if w.kv.is_some() && !fused {
            let push = self.attention_push(layer, scales, (q, k, v), q, inputs);
            let kind = if tiled { flag::TILED } else { 0 };
            self.program.dispatch(Dispatch {
                kernel: Kernel::Cache,
                constants: constants(flags | kind | norm_flag(&w.k_norm)),
                push,
                groups: Groups([spec.n_head_kv as u32, inputs.len() as u32, 1]),
                reads: reads.clone(),
                writes: vec![cache(layer.index)],
            });
        }
        if active.is_empty() {
            return;
        }
        let mut set = |on: bool, flag: u32| flags |= if on { flag } else { 0 };
        set(fused, flag::FUSED);
        set(many, flag::TILED | flag::HALVES);
        set(config.attention_softcap > 0.0, flag::SOFTCAP);
        set(w.sinks.is_some(), flag::SINKS);
        set(!config.causal, flag::BOTH_WAYS);
        set(config.chunked, flag::CHUNKED);
        let grows = |temperature: &Temperature| !temperature.unrotated || spec.rope_dims == 0;
        let temperature = config.temperature.filter(grows);
        set(temperature.is_some(), flag::TEMPERATURE);
        if let Some(gate) = w.gate {
            let per_head = model.weights.matrix(gate).rows == spec.n_head;
            set(per_head, flag::HEAD_GATES);
            set(!per_head, flag::GATES);
            reads.push(scratch.gates);
        }
        let flags = flags | norm_flag(&w.q_norm);
        reads.push(cache(source));
        // Heads that the matrix units take whole.
        if matches!(route, Route::Many { whole: true })
            && spec.head_dim % 16 == 0
            && matches!(self.subgroup, 32 | 64)
        {
            return self.attend_many(layer, constants(flags), (q, k, v), attended, active, reads);
        }
        let mut step = Dispatch {
            kernel: Kernel::Attend,
            constants: constants(flags),
            push: self.attention_push(layer, scales, (q, k, v), attended, active),
            groups: Groups([spec.n_head as u32, active.len() as u32, 1]),
            reads,
            writes: vec![attended],
        };
        if let Route::Fused { single } = route {
            step.writes.push(cache(layer.index));
            if !single {
                // The keys of all rows come first.
                let none = active.start..active.start;
                let push = self.attention_push(layer, scales, (q, k, v), attended, &none);
                self.program.dispatch(Dispatch {
                    push,
                    reads: vec![q, k, v, q_scales, k_scales],
                    writes: vec![cache(layer.index)],
                    ..step.clone()
                });
            }
        }
        self.program.dispatch(step);
    }

    /// Attention of many rows of one conversation, with matrix units.
    fn attend_many(
        &mut self,
        layer: &DeviceLayer,
        mut constants: [u32; CONSTANTS],
        (q, k, v): (Span, Span, Span),
        attended: Span,
        active: &Range<usize>,
        mut reads: Vec<Span>,
    ) {
        let spec = &layer.spec;
        let queries = active.len().next_multiple_of(64) * spec.q_dim() / 2;
        let query = self.scratch.query.floats(0, queries);
        let push = self.attention_push(layer, &None, (q, k, v), query, active);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Query,
            constants,
            push,
            groups: Groups([spec.n_head as u32, active.len() as u32, 1]),
            reads: vec![q, self.scratch.scales[2]],
            writes: vec![query],
        });
        // The registers hold the queries of so many rows.
        let rows = match spec.head_dim {
            ..=64 => 64,
            65..=128 => 32,
            _ => 16,
        };
        constants[4] = rows;
        constants[5] = 128 / self.subgroup;
        reads[0] = query;
        let push = self.attention_push(layer, &None, (query, k, v), attended, active);
        self.program.dispatch(Dispatch {
            kernel: Kernel::AttendMany,
            constants,
            push,
            groups: Groups([spec.n_head as u32, (active.len() as u32).div_ceil(rows), 1]),
            reads,
            writes: vec![attended],
        });
    }

    /// A feed-forward network on some rows, which adds to those rows of the
    /// hidden state.
    fn dense(
        &mut self,
        layer: &DeviceLayer,
        input: Input,
        scales: Option<Span>,
        few: bool,
        rows: Range<usize>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let (d, n_ff) = (padded(config.n_embd), padded(layer.spec.n_ff));
        let count = rows.len();
        let x = scratch.x.floats(rows.start * d, count * d);
        let activation = layer.spec.activation.unwrap_or(config.activation);
        let w = &layer.ffn;
        let (gate, up) = (
            scratch.gate.floats(0, count * n_ff),
            scratch.up.floats(0, count * n_ff),
        );
        let up = match w.gate {
            Some(wg) => {
                let matrix = model.weights.matrix(wg);
                self.multiply(matrix, input, Output::Write(gate), count, n_ff);
                let matrix = model.weights.matrix(w.up);
                self.multiply(matrix, input, Output::Write(up), count, n_ff);
                Some(up)
            }
            None => {
                let matrix = model.weights.matrix(w.up);
                self.multiply(matrix, input, Output::Write(gate), count, n_ff);
                None
            }
        };
        let down = model.weights.matrix(w.down);
        // Applied on the way, the activation is computed for every few rows
        // of the matrix. That is cheaper than a step of its own up to a size.
        let input = match count <= FEW && down.rows * down.cols <= self.fused_activation {
            true => Input::Gated {
                gate,
                up,
                scales,
                activation,
            },
            false => {
                let act = scratch.act.floats(0, count * n_ff);
                self.gate(gate, up, scales, act, activation, (count, n_ff, false));
                Input::Plain(act)
            }
        };
        // The norm of the next block's attention, or none after the last.
        let following = model
            .layers
            .iter()
            .find(|next| next.index == layer.index + 1);
        let next = following.and_then(|next| next.attn_apart).filter(|_| few);
        self.add_block(down, input, layer.ffn_post_norm, next, x, rows);
    }

    /// Multiplies the last matrix of a block by its input, and adds the
    /// result to the rows of the hidden state at `x`, behind a norm if the
    /// model has one there.
    fn add_block(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        post_norm: Option<Loaded>,
        next: Option<Loaded>,
        x: Span,
        rows: Range<usize>,
    ) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let count = rows.len();
        let factor = config.residual_scale;
        let next = next.map(|gain| model.weights.span(gain));
        let Some(gain) = post_norm else {
            return self.multiply(matrix, input, Output::Add(x, factor, next), count, d);
        };
        let update = self.scratch.update.floats(0, count * d);
        self.multiply(matrix, input, Output::Write(update), count, d);
        let gain = model.weights.span(gain);
        let mut constants = [0; CONSTANTS];
        constants[1] = 1 | 2 | if next.is_some() { 4 | 32 | 64 } else { 0 };
        let gained = match next {
            Some(_) => self.scratch.gained.floats(rows.start * d, count * d),
            None => x,
        };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&update)
                .span(&gain)
                .span(&gained)
                .span(&next.unwrap_or(gain))
                .span(&gain)
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(d / 4)
                .u32(0)
                .f32(factor)
                .f32(config.norm_eps)
                .f32(config.post_eps()),
            groups: Groups([count as u32, 1, 1]),
            reads: vec![update],
            writes: vec![x, gained],
        });
    }

    /// Normalizes rows of the hidden state into `out`.
    fn norm(&mut self, norm: &DeviceNorm, rows: Range<usize>, out: Span, stride: usize) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        let out = out.floats(0, rows.len() * stride);
        let weights = &model.weights;
        let (gain, bias) = (
            norm.gain.map(|gain| weights.span(gain)),
            norm.bias.map(|bias| weights.span(bias)),
        );
        let mut constants = [0; CONSTANTS];
        constants[1] = 4
            | if config.layer_norm { 8 } else { 0 }
            | if bias.is_some() { 16 } else { 0 }
            | if gain.is_some() { 32 } else { 0 };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&out)
                .span(&gain.unwrap_or(x))
                .span(&bias.unwrap_or(x))
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(stride / 4)
                .u32(0)
                .f32(1.0)
                .f32(config.norm_eps)
                .f32(config.norm_eps),
            groups: Groups([rows.len() as u32, 1, 1]),
            reads: vec![x],
            writes: vec![out],
        });
    }

    /// What an RMS norm scales `count` rows of `x` by. They may be tiles.
    fn reduce(
        &mut self,
        x: Span,
        scales: Span,
        width: usize,
        stride: usize,
        count: usize,
        tiled: bool,
    ) {
        let mut constants = [0; CONSTANTS];
        constants[1] = tiled.into();
        self.program.dispatch(Dispatch {
            kernel: Kernel::Reduce,
            constants,
            push: Push::new()
                .span(&x)
                .span(&scales)
                .u32(width)
                .u32(stride / 4)
                .f32(self.model.config.norm_eps),
            groups: Groups([count as u32, 1, 1]),
            reads: vec![x],
            writes: vec![scales.floats(0, count)],
        });
    }

    /// The activation as a step of its own, on `count` rows of `width`.
    /// Everything may be tiles.
    fn gate(
        &mut self,
        gate: Span,
        up: Option<Span>,
        scales: Option<Span>,
        out: Span,
        activation: Activation,
        (count, width, tiled): (usize, usize, bool),
    ) {
        let (kind, parameters) = activation_code(activation);
        let mut constants = [0; CONSTANTS];
        constants[1] = kind;
        constants[2] = up.is_some().into();
        constants[3] = scales.is_some().into();
        constants[4] = tiled.into();
        let mut push = Push::new()
            .span(&gate)
            .span(&up.unwrap_or(gate))
            .span(&out)
            .span(&scales.unwrap_or(gate));
        for parameter in parameters {
            push = push.f32(parameter);
        }
        let mut reads = vec![gate];
        reads.extend(up);
        reads.extend(scales);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gate,
            constants,
            push: push.u32(width / 4),
            groups: Groups([(width / 4).div_ceil(128) as u32, count as u32, 1]),
            reads,
            writes: vec![out],
        });
    }

    /// Multiplies a matrix by the rows of `input`. Rows of the result are
    /// `stride` floats apart.
    fn multiply(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        output: Output,
        count: usize,
        stride: usize,
    ) {
        let width = padded(matrix.cols);
        for first in (0..count).step_by(FEW) {
            let vectors = (count - first).min(FEW);
            self.few(
                matrix,
                input,
                output,
                first..first + vectors,
                (width, stride),
            );
        }
    }

    /// The product with many rows, which are tiles. So is the result, whose
    /// rows are `stride` wide.
    fn many(&mut self, matrix: &DeviceMatrix, x: Span, y: Span, count: usize, stride: usize) {
        self.many_parts(matrix, x, y, count, stride, 1);
    }

    /// The same, where the columns may be split into ranges if that keeps the
    /// device busier. What reads the results adds them up.
    fn many_parts(
        &mut self,
        matrix: &DeviceMatrix,
        x: Span,
        y: Span,
        count: usize,
        stride: usize,
        most: usize,
    ) -> Parts {
        let width = padded(matrix.cols);
        // A subgroup sums 64 rows for up to 128 vectors, and two of them share
        // the rows that they unpack.
        let across = across(count).min(self.most_across);
        let subgroups = across.div_ceil(128);
        let part_vectors = across / subgroups / 16;
        let groups = matrix.cols.div_ceil(32);
        let (down, over) = (matrix.rows.div_ceil(64), count.div_ceil(across));
        let mut ranges = 1;
        while 2 * ranges <= most && down * over * ranges < self.at_once && groups >= 16 * ranges {
            ranges *= 2;
        }
        let region = tiles(count, stride) / 2;
        let constants = [
            self.subgroup * subgroups as u32,
            matrix.format as u32,
            64,
            across as u32,
            0,
            4,
            part_vectors as u32,
        ];
        let x = x.floats(0, tiles(count, width));
        let y = y.floats(0, 2 * region * ranges);
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatMul,
            constants,
            push: Push::new()
                .span(&matrix.span)
                .span(&x)
                .span(&y)
                .u32(matrix.rows)
                .u32(groups)
                .u32(matrix.stride())
                .u32(count)
                .u32(width)
                .u32(stride)
                .u32(groups.div_ceil(ranges))
                .u32(region),
            groups: Groups([down as u32, over as u32, ranges as u32]),
            reads: vec![x],
            writes: vec![y],
        });
        if let Some(bias) = matrix.bias {
            self.program.dispatch(Dispatch {
                kernel: Kernel::Bias,
                constants: [0; CONSTANTS],
                push: Push::new()
                    .span(&y)
                    .span(&bias)
                    .u32(matrix.rows.div_ceil(4))
                    .u32(stride / 4),
                groups: Groups([(matrix.rows as u32).div_ceil(4 * 128), count as u32, 1]),
                reads: vec![],
                writes: vec![y.floats(0, 2 * region)],
            });
        }
        Parts { ranges, region }
    }

    /// A layer for a batch of many rows, with matrix units.
    fn layer_of_many(
        &mut self,
        layer: &DeviceLayer,
        inputs: Range<usize>,
        active: Range<usize>,
        shape: &Shape,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let spec = &layer.spec;
        let w = &layer.attention;
        let d = padded(config.n_embd);
        let (q_dim, kv_dim) = (padded(spec.q_dim()), padded(spec.kv_dim()));
        let (count, kept) = (active.len(), inputs.len());
        // The projections.
        let h = scratch.h.floats(0, tiles(kept, d));
        self.normalize_many(layer.attn_norm.as_ref(), inputs.clone(), h);
        let q = scratch.q.floats(0, tiles(count, q_dim));
        let (k, v) = self.keys_and_values(kept, kv_dim, true);
        let mut values = v;
        if let Some((wk, wv)) = &w.kv {
            self.many(model.weights.matrix(*wk), h, k, kept, kv_dim);
            match wv {
                Some(wv) => self.many(model.weights.matrix(*wv), h, v, kept, kv_dim),
                None => values = k,
            }
        }
        if count > 0 {
            self.many(model.weights.matrix(w.q), h, q, count, q_dim);
            if let Some(gate) = w.gate {
                let matrix = model.weights.matrix(gate);
                let width = padded(matrix.rows);
                let out = scratch.gates.floats(0, tiles(count, width));
                self.many(matrix, h, out, count, width);
            }
        }
        // A network beside attention reads the hidden state as it was.
        let beside = scratch.beside.floats(
            0,
            match config.parallel {
                true => tiles(count, d),
                false => 0,
            },
        );
        if config.parallel && layer.ffn_norm.is_some() && count > 0 {
            self.normalize_many(layer.ffn_norm.as_ref(), active.clone(), beside);
        }
        let attended = scratch.attended.floats(0, tiles(count, q_dim));
        let route = Route::Many { whole: shape.whole };
        self.attend(
            layer,
            &None,
            (q, k, values),
            attended,
            (&inputs, &active),
            route,
        );
        if count == 0 {
            return;
        }
        let matrix = model.weights.matrix(w.out);
        let parts = self.many_parts(matrix, attended, scratch.update, count, d, RANGES);
        self.pending = Some(Pending {
            rows: active.clone(),
            post_norm: layer.attn_post_norm,
            parts,
        });

        // The feed-forward network.
        let input = match (&layer.ffn_norm, config.parallel) {
            (None, true) => h,
            (Some(_), true) => beside,
            (norm, false) => {
                let out = scratch.h.floats(0, tiles(count, d));
                self.normalize_many(norm.as_ref(), active.clone(), out);
                out
            }
        };
        self.add_pending();
        let n_ff = padded(spec.n_ff);
        let gate = scratch.gate.floats(0, tiles(count, n_ff));
        let up = scratch.up.floats(0, tiles(count, n_ff));
        let up = match layer.ffn.gate {
            Some(wg) => {
                self.many(model.weights.matrix(wg), input, gate, count, n_ff);
                self.many(model.weights.matrix(layer.ffn.up), input, up, count, n_ff);
                Some(up)
            }
            None => {
                self.many(model.weights.matrix(layer.ffn.up), input, gate, count, n_ff);
                None
            }
        };
        let activation = spec.activation.unwrap_or(config.activation);
        let act = scratch.act.floats(0, tiles(count, n_ff));
        self.gate(gate, up, None, act, activation, (count, n_ff, true));
        let matrix = model.weights.matrix(layer.ffn.down);
        let parts = self.many_parts(matrix, act, scratch.update, count, d, RANGES);
        self.pending = Some(Pending {
            rows: active,
            post_norm: layer.ffn_post_norm,
            parts,
        });
    }

    /// Normalizes rows of the hidden state into tiles. What the hidden state
    /// still has to be added joins it on the way.
    fn normalize_many(&mut self, norm: Option<&DeviceNorm>, rows: Range<usize>, out: Span) {
        let pending = match &self.pending {
            Some(pending) if pending.rows == rows => self.pending.take(),
            Some(_) => {
                self.add_pending();
                None
            }
            None => None,
        };
        let norm = norm.map_or((None, None, false), |norm| (norm.gain, norm.bias, true));
        self.combine(pending, norm, rows, Some(out));
    }

    /// Adds what is pending to the hidden state.
    fn add_pending(&mut self) {
        if let Some(pending) = self.pending.take() {
            let rows = pending.rows.clone();
            self.combine(Some(pending), (None, None, false), rows, None);
        }
    }

    /// Adds an update to rows of the hidden state, and normalizes them into
    /// `out` as tiles. The norm is its gains, its bias, and whether there is
    /// one.
    fn combine(
        &mut self,
        pending: Option<Pending>,
        (gain, bias, norm): (Option<Loaded>, Option<Loaded>, bool),
        rows: Range<usize>,
        out: Option<Span>,
    ) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let count = rows.len();
        let x = self.scratch.x.floats(rows.start * d, count * d);
        let span = |loaded: Option<Loaded>| loaded.map_or(x, |loaded| model.weights.span(loaded));
        let mut parts = 0;
        let mut set = |on: bool, part: u32| parts |= if on { part } else { 0 };
        set(pending.is_some(), 1);
        set(pending.as_ref().is_some_and(|p| p.post_norm.is_some()), 2);
        set(out.is_some(), 4 | 128);
        set(out.is_some() && norm && config.layer_norm, 8);
        set(bias.is_some(), 16);
        set(gain.is_some(), 32);
        set(!norm, 64);
        let mut constants = [0; CONSTANTS];
        constants[1] = parts;
        let mut reads = vec![x];
        let mut writes = Vec::new();
        let mut region = 0;
        if let Some(pending) = &pending {
            let Parts {
                ranges,
                region: size,
            } = pending.parts;
            constants[2] = ranges as u32;
            region = size;
            reads.push(self.scratch.update.floats(0, 2 * ranges * size));
            writes.push(x);
        }
        writes.extend(out);
        let post = pending.as_ref().and_then(|pending| pending.post_norm);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&self.scratch.update)
                .span(&span(post))
                .span(&out.unwrap_or(x))
                .span(&span(gain))
                .span(&span(bias))
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(d / 4)
                .u32(region)
                .f32(config.residual_scale)
                .f32(config.norm_eps)
                .f32(config.post_eps()),
            groups: Groups([count as u32, 1, 1]),
            reads,
            writes,
        });
    }

    /// The product with a few rows of the input.
    fn few(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        output: Output,
        rows: Range<usize>,
        (width, stride): (usize, usize),
    ) {
        let vectors = rows.len();
        let cut = |span: Span| span.floats(rows.start * width, vectors * width);
        let mut reads = Vec::with_capacity(3);
        let mut parameters = [0.0; 4];
        let (x, second, scales, code) = match input {
            Input::Plain(x) => (cut(x), None, None, 0),
            Input::Gated {
                gate,
                up,
                scales,
                activation,
            } => {
                let (kind, values) = activation_code(activation);
                parameters = values;
                let scales = scales.map(|scales| scales.floats(rows.start, vectors));
                let up = up.map(cut);
                reads.extend(up);
                reads.extend(scales);
                let gated = if up.is_some() { 4 } else { 0 };
                let scaled = if scales.is_some() { 8 } else { 0 };
                (cut(gate), up, scales, 2 | gated | scaled | kind << 4)
            }
        };
        reads.push(x);
        let place = |span: Span| span.floats(rows.start * stride, vectors * stride);
        let (y, factor, cap, mut parts) = match output {
            Output::Write(y) => (place(y), 1.0, 0.0, 0),
            Output::Add(y, factor, _) => (place(y), factor, 0.0, 2),
            Output::Logits(y, factor, cap) => (place(y), factor, cap, 4),
        };
        parts |= u32::from(matrix.bias.is_some());
        // What is stored again times the gains of the next norm is where the
        // rows of the hidden state are, in a buffer of its own.
        let mut writes = vec![y];
        let mut gained = (y, y);
        if let Output::Add(_, _, Some(next)) = output {
            parts |= 8;
            let offset = y.address - self.scratch.x.address;
            let copy = self.scratch.gained.slice(offset, y.bytes);
            gained = (copy, next);
            writes.push(copy);
        }
        let per_group = match vectors {
            ..=4 => self.rows_at_once,
            _ => self.rows_at_once / 2,
        };
        let constants = [
            self.subgroup,
            matrix.format as u32,
            per_group,
            vectors as u32,
            code,
            parts,
            1,
        ];
        let mut push = Push::new()
            .span(&matrix.span)
            .span(&x)
            .span(&second.unwrap_or(x))
            .span(&scales.unwrap_or(x))
            .span(&y)
            .span(&matrix.bias.unwrap_or(x))
            .span(&gained.0)
            .span(&gained.1);
        for parameter in parameters {
            push = push.f32(parameter);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatVec,
            constants,
            push: push
                .u32(matrix.rows)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(width / 4)
                .u32(stride)
                .f32(factor)
                .f32(cap),
            groups: Groups([(matrix.rows as u32).div_ceil(per_group), 1, 1]),
            reads,
            writes,
        });
    }

    /// The parameters of an attention dispatch. Those that few models need
    /// are written to memory.
    fn attention_push(
        &mut self,
        layer: &DeviceLayer,
        scales: &Option<Span>,
        (q, k, v): (Span, Span, Span),
        result: Span,
        rows: &Range<usize>,
    ) -> Push {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let spec = &layer.spec;
        let w = &layer.attention;
        let weights = &model.weights;
        let gain =
            |norm: &Option<(Loaded, NormKind)>| norm.map_or(q, |(gain, _)| weights.span(gain));
        let [_, _, q_scales, k_scales] = scratch.scales;
        let start = self.rope_starts.get(layer.rope_kind).copied().unwrap_or(0);

        let mut bytes = Vec::with_capacity(RARE);
        let sinks = w.sinks.map_or(q, |sinks| weights.span(sinks));
        for span in [q_scales, k_scales, sinks, scratch.gates] {
            bytes.extend_from_slice(&span.address.to_le_bytes());
        }
        for value in [config.clamp_qkv, config.attention_softcap] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.resize(RARE, 0);
        let at = self.argument_bytes.len();
        self.argument_bytes.extend_from_slice(&bytes);
        let rare = self.arguments.slice(at as u64, RARE as u64);

        Push::new()
            .span(&q)
            .span(&k)
            .span(&v)
            .span(&result)
            .span(&scratch.rows)
            .span(&scratch.rope.floats(start, 0))
            .span(&scales.unwrap_or(q))
            .span(&gain(&w.q_norm))
            .span(&gain(&w.k_norm))
            .span(&rare)
            .u32(padded(spec.q_dim()))
            .u32(padded(spec.kv_dim()))
            .u32(padded(spec.q_dim()))
            .u32(spec.n_head)
            .u32(spec.n_head_kv)
            .u32(spec.kv_source.unwrap_or(layer.index))
            .u32(spec.window)
            .u32(rows.start)
            .f32(spec.attention_scale)
            .f32(config.norm_eps)
            .u32(rows.len())
    }
}

impl DeviceModel {
    /// Finds the norms that a few rows take apart: RMS norms whose readers
    /// have no biases, since those join a projection after its scale, and no
    /// norms over all heads, which read projections that are scaled.
    pub fn take_norms_apart(&mut self) {
        let DeviceModel {
            config,
            layers,
            weights,
            ..
        } = self;
        let biased = |map: &Loaded| weights.matrix(*map).bias.is_some();
        for layer in layers {
            let apart = |norm: &Option<DeviceNorm>| match norm {
                Some(DeviceNorm { gain, bias: None }) if !config.layer_norm => *gain,
                _ => None,
            };
            let w = &layer.attention;
            let mut maps = vec![w.q];
            maps.extend(w.gate);
            if let Some((k, v)) = w.kv {
                maps.push(k);
                maps.extend(v);
            }
            let norms = [w.q_norm, w.k_norm];
            let wide = norms
                .iter()
                .flatten()
                .any(|(_, kind)| *kind == NormKind::Row);
            // A network beside attention may read what attention does.
            let shared = config.parallel && layer.ffn_norm.is_none();
            if !wide && !shared && !maps.iter().any(biased) {
                layer.attn_apart = apart(&layer.attn_norm);
            }
            let mut maps = vec![layer.ffn.up];
            maps.extend(layer.ffn.gate);
            if !config.parallel && !maps.iter().any(biased) {
                layer.ffn_apart = apart(&layer.ffn_norm);
            }
        }
    }

    /// The gains that the hidden state of a few rows is multiplied by before
    /// the first layer.
    pub fn first_gain(&self) -> Option<Loaded> {
        self.layers.first()?.attn_apart
    }
}

/// Bytes of arguments that a program of `layers` layers has at most.
pub fn argument_bytes(layers: usize) -> u64 {
    4 * (layers * RARE) as u64
}
