//! The residual streams of Gemma 3n (AltUp) as programs.
//!
//! One stream is active: it is the hidden state that attention and the
//! network read and add to, where the hidden state always is. The others are
//! rows of floats in a buffer of their own, the rows of one stream after
//! those of the one before it. Before each block a router predicts every
//! stream from all of them, and after it the router corrects them by how far
//! the block moved the active one. The block's own input then joins every
//! stream but the active one. Beside attention runs LAuReL, a learned
//! low-rank residual. `streams.comp` does what is between the products.
//!
//! The streams of a conversation are made again for every batch, so they
//! are no state of it. The layers of such a model all run on one device.

use std::ops::Range;

use super::load::Loaded;
use super::record::{
    DeviceLayer, DevicePerLayer, FEW, Input, Output, RANGES, Recorder, padded, tiles,
};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Push, Span};
use crate::model::config::Activation;

/// How the streams other than the active one are made of the embeddings, and
/// taken back at the end.
pub struct DeviceAltup {
    /// Streams, the active one included.
    pub streams: usize,
    pub proj: Vec<Loaded>,
    pub unembed: Vec<Loaded>,
}

/// What a block of Gemma 3n has besides attention and its network.
pub struct DeviceAltupLayer {
    /// The router's rows, as floats, and the gains of its norm.
    pub router: Loaded,
    pub router_norm: Loaded,
    /// The rows of coefficients that the router's scores make, as floats:
    /// how each stream predicts each one, and how far each is corrected.
    pub predict: Loaded,
    pub correct: Loaded,
    /// What the active stream is multiplied by for the gate of the block's
    /// own input.
    pub correct_scale: Loaded,
    /// LAuReL: down to its rank, and up again, and the gains of its norm.
    pub laurel_down: Loaded,
    pub laurel_up: Loaded,
    pub laurel_norm: Loaded,
}

/// The modes of `streams.comp`.
mod mode {
    pub const START: u32 = 0;
    pub const PREDICT: u32 = 1;
    pub const CORRECT: u32 = 2;
    pub const SPREAD: u32 = 3;
    pub const LAUREL: u32 = 4;
    pub const END: u32 = 5;
}

/// A step of `streams.comp` on some rows, and what it reads besides the
/// streams. Its fields are those of the shader's arguments.
struct Step {
    mode: u32,
    /// 1: `first` is tiles. 2: `third` is. 4: what a correction writes for
    /// the gate of the block's own input is.
    tiled: u32,
    ranges: usize,
    rows: Range<usize>,
    /// The router: its rows, the gains of its norm, and its coefficients.
    router: Option<(Loaded, Loaded, Loaded)>,
    first: Option<Span>,
    second: Option<Span>,
    third: Option<Span>,
    row_quads: usize,
    region: usize,
    eps: f32,
    reads: Vec<Span>,
    writes: Vec<Span>,
}

impl Step {
    fn new(mode: u32, rows: Range<usize>, eps: f32) -> Step {
        Step {
            mode,
            tiled: 0,
            ranges: 0,
            rows,
            router: None,
            first: None,
            second: None,
            third: None,
            row_quads: 0,
            region: 0,
            eps,
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }
}

impl Recorder<'_> {
    /// Floats from one stream's rows to the next one's, in the buffers of
    /// the streams and of the predictions.
    fn stream_floats(&self) -> usize {
        self.scratch.layer_rows * padded(self.model.config.n_embd)
    }

    /// Records a step of `streams.comp`.
    fn streams_step(&mut self, step: Step) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let altup = model.altup.as_ref().expect("a model with streams");
        let d = padded(config.n_embd);
        let rows = step.rows;
        let block = self.stream_floats();
        // The streams and the predictions start at the first row, as the
        // hidden state does.
        let from =
            |span: Span| span.floats(rows.start * d, span.bytes as usize / 4 - rows.start * d);
        let x = scratch.x.floats(rows.start * d, rows.len() * d);
        let (streams, predicted) = (from(scratch.streams), from(scratch.predicted));
        let weights = &model.weights;
        let (router, gain, coefs) = match step.router {
            Some((router, gain, coefs)) => (
                weights.span(router),
                weights.span(gain),
                weights.span(coefs),
            ),
            None => (x, x, x),
        };
        let mut constants = [0; CONSTANTS];
        constants[1] = step.mode;
        constants[2] = step.tiled;
        constants[3] = step.ranges as u32;
        constants[4] = altup.streams as u32;
        let mut reads = step.reads;
        reads.push(x);
        let mut writes = step.writes;
        writes.push(x);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Streams,
            constants,
            push: Push::new()
                .span(&x)
                .span(&streams)
                .span(&predicted)
                .span(&router)
                .span(&gain)
                .span(&coefs)
                .span(&step.first.unwrap_or(x))
                .span(&step.second.unwrap_or(x))
                .span(&step.third.unwrap_or(x))
                .u32(config.n_embd)
                .u32(block / 4)
                .u32(step.row_quads)
                .u32(step.region)
                .u32(d)
                .f32(step.eps)
                .f32(1.0 / config.n_embd as f32),
            groups: Groups([rows.len() as u32, 1, 1]),
            reads,
            writes,
        });
    }

    /// The streams other than the active one, of `count` rows: projections
    /// of the embeddings, scaled to their length.
    pub(super) fn streams_start(&mut self, altup: &DeviceAltup, count: usize) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let tiled = self.matrices && count > FEW;
        // The products go where the predictions will be.
        let block = match tiled {
            true => tiles(count, d),
            false => self.stream_floats(),
        };
        let x = scratch.x.floats(0, count * d);
        let h = match tiled {
            true => scratch.h.floats(0, tiles(count, d)),
            false => x,
        };
        if tiled {
            self.normalize_many(None, 0..count, h);
        }
        for (s, proj) in altup.proj.iter().enumerate() {
            let matrix = model.weights.matrix(*proj);
            let out = scratch.predicted.floats(s * block, block);
            match tiled {
                true => self.many(matrix, h, out, count, d),
                false => self.multiply(matrix, Input::Plain(x), Output::Write(out), count, d),
            }
        }
        let products = scratch.predicted;
        let mut step = Step::new(mode::START, 0..count, model.config.norm_eps);
        step.tiled = tiled.into();
        step.first = Some(products);
        step.row_quads = d / 4;
        step.region = block / 2;
        step.reads = vec![products];
        step.writes = vec![scratch.streams];
        self.streams_step(step);
    }

    /// The hidden state of `rows` at the end: the average of the active
    /// stream and the others taken back, each scaled to its length.
    pub(super) fn streams_end(&mut self, altup: &DeviceAltup, rows: Range<usize>) {
        if rows.is_empty() {
            return;
        }
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        let block = self.stream_floats();
        for (s, unembed) in altup.unembed.iter().enumerate() {
            let matrix = model.weights.matrix(*unembed);
            let stream = scratch
                .streams
                .floats(s * block + rows.start * d, count * d);
            let out = scratch.predicted.floats(s * block, count * d);
            self.multiply(matrix, Input::Plain(stream), Output::Write(out), count, d);
        }
        let products = scratch.predicted;
        let mut step = Step::new(mode::END, rows, model.config.norm_eps);
        step.first = Some(products);
        step.row_quads = d / 4;
        step.reads = vec![products];
        self.streams_step(step);
    }

    /// The predictions of every stream, before a block, for `rows`. The
    /// active one is the hidden state that the block reads.
    pub(super) fn predict(&mut self, w: &DeviceAltupLayer, rows: Range<usize>) {
        let scratch = *self.scratch;
        let mut step = Step::new(mode::PREDICT, rows, self.model.config.norm_eps);
        step.router = Some((w.router, w.router_norm, w.predict));
        step.reads = vec![scratch.streams];
        step.writes = vec![scratch.predicted];
        self.streams_step(step);
    }

    /// LAuReL on a few rows, beside attention, whose normalized input is
    /// `h`: its output joins the hidden state.
    pub(super) fn laurel_few(&mut self, w: &DeviceAltupLayer, h: Span, rows: Range<usize>) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        let down = model.weights.matrix(w.laurel_down);
        let rank = padded(down.rows);
        let low = scratch.low.floats(0, count * rank);
        self.clear_rest(low, down.rows);
        self.multiply(down, Input::Plain(h), Output::Write(low), count, rank);
        let up = model.weights.matrix(w.laurel_up);
        let laurel = scratch.laurel.floats(0, count * d);
        self.multiply(up, Input::Plain(low), Output::Write(laurel), count, d);
        self.join_laurel(w, (laurel, false), (h, false), rows);
    }

    /// LAuReL's output for many rows whose normalized input is tiles.
    ///
    /// The first product is kept 16 times smaller, as products are, and is
    /// read as it is: so the second is 256 times smaller.
    /// [`join_laurel`](Self::join_laurel) makes up for that.
    pub(super) fn laurel_many(&mut self, w: &DeviceAltupLayer, h: Span, count: usize) -> Span {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let down = model.weights.matrix(w.laurel_down);
        let rank = padded(down.rows);
        let low = scratch.low.floats(0, tiles(count, rank));
        self.many(down, h, low, count, rank);
        let up = model.weights.matrix(w.laurel_up);
        let laurel = scratch.laurel.floats(0, tiles(count, d));
        self.many(up, low, laurel, count, d);
        laurel
    }

    /// LAuReL's output joins the hidden state of `rows` behind its norm,
    /// with the block's normalized input `h`, and the sum is divided by the
    /// square root of two. Each is rows of floats or tiles.
    pub(super) fn join_laurel(
        &mut self,
        w: &DeviceAltupLayer,
        (laurel, laurel_tiles): (Span, bool),
        (h, h_tiles): (Span, bool),
        rows: Range<usize>,
    ) {
        let model = self.model;
        let d = padded(model.config.n_embd);
        // An output 16 times too small is normalized the same with an
        // epsilon 256 times smaller.
        let eps = match laurel_tiles {
            true => model.config.norm_eps / 256.0,
            false => model.config.norm_eps,
        };
        let mut step = Step::new(mode::LAUREL, rows, eps);
        step.tiled = u32::from(laurel_tiles) | if h_tiles { 2 } else { 0 };
        step.first = Some(laurel);
        step.second = Some(model.weights.span(w.laurel_norm));
        step.third = Some(h);
        step.row_quads = d / 4;
        step.reads = vec![laurel, h];
        self.streams_step(step);
    }

    /// The correction of every stream after a block on a few rows, and the
    /// block's own input, which joins every stream but the active one.
    pub(super) fn correct_few(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceAltupLayer,
        per_layer: &DevicePerLayer,
        rows: Range<usize>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        let gated = scratch.h.floats(0, count * d);
        self.correct(w, (gated, false), rows.clone());
        // The gate of the input, through a GELU and times the input.
        let gate = model.weights.matrix(per_layer.gate);
        let width = padded(gate.rows);
        let gates = scratch.gate.floats(0, count * width);
        self.multiply(
            gate,
            Input::Plain(gated),
            Output::Write(gates),
            count,
            width,
        );
        let inputs = self.layer_inputs(layer.index, rows.clone());
        let input = Input::Gated {
            gate: gates,
            up: Some(inputs),
            scales: None,
            activation: Activation::Gelu,
        };
        let proj = model.weights.matrix(per_layer.proj);
        let update = scratch.update.floats(0, count * d);
        self.multiply(proj, input, Output::Write(update), count, d);
        self.spread(per_layer, (update, 0, 0), rows);
    }

    /// The same for many rows, whose network's output is still pending.
    pub(super) fn correct_many(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceAltupLayer,
        per_layer: &DevicePerLayer,
        rows: Range<usize>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        self.add_pending();
        let gated = scratch.h.floats(0, tiles(count, d));
        self.correct(w, (gated, true), rows.clone());
        let gate = model.weights.matrix(per_layer.gate);
        let width = padded(gate.rows);
        let gates = scratch.gate.floats(0, tiles(count, width));
        self.many(gate, gated, gates, count, width);
        let act = scratch.act.floats(0, tiles(count, width));
        let inputs = self.layer_inputs(layer.index, rows.clone());
        self.gate_inputs(gates, inputs, act, (count, width));
        let proj = model.weights.matrix(per_layer.proj);
        let parts = self.many_parts(proj, act, scratch.update, count, d, RANGES);
        self.spread(
            per_layer,
            (scratch.update, parts.ranges, parts.region),
            rows,
        );
    }

    /// The correction of every stream after a block, for `rows`. The active
    /// stream is written once more to `gated`, times its gains, as rows of
    /// floats or tiles.
    fn correct(&mut self, w: &DeviceAltupLayer, (gated, tiled): (Span, bool), rows: Range<usize>) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let mut step = Step::new(mode::CORRECT, rows, model.config.norm_eps);
        step.router = Some((w.router, w.router_norm, w.correct));
        step.tiled = if tiled { 4 } else { 0 };
        step.first = Some(model.weights.span(w.correct_scale));
        step.second = Some(gated);
        step.row_quads = d / 4;
        step.reads = vec![scratch.predicted];
        step.writes = vec![scratch.streams, gated];
        self.streams_step(step);
    }

    /// The block's own input, projected up to `update`, joins every stream
    /// but the active one behind its norm. The update is rows of floats, or
    /// the results of `ranges` ranges of columns as tiles, `region` pairs
    /// apart.
    fn spread(
        &mut self,
        per_layer: &DevicePerLayer,
        (update, ranges, region): (Span, usize, usize),
        rows: Range<usize>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        let mut step = Step::new(mode::SPREAD, rows, model.config.norm_eps);
        step.ranges = ranges;
        step.first = Some(update);
        step.second = Some(model.weights.span(per_layer.post_norm));
        step.row_quads = d / 4;
        step.region = region;
        let read = match ranges {
            0 => update.floats(0, count * d),
            _ => update.floats(0, 2 * ranges * region),
        };
        step.reads = vec![read, scratch.streams];
        step.writes = vec![scratch.streams];
        self.streams_step(step);
    }
}
