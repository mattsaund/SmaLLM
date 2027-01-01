//! The pass through an encoder's blocks. See `encoder.rs`.

use std::cell::UnsafeCell;

use super::{Encoder, EncoderLayer, Network, Places};
use crate::model::config::{Activation, Config};
use crate::model::distance::take_slope;
use crate::model::forward::{
    apply_gate, choose, group_by_expert, multiply_by_experts, normalize, normalize_rows, read_row,
};
use crate::model::matmul::{ActScratch, Engine, SharedOutput, Target};
use crate::model::rope::rotate;
use crate::model::session::Input;
use crate::model::weights::{Experts, Norm};

/// Reads `input`, which was checked, and returns what comes out for each
/// position, a row of `n_embd` floats.
pub(in crate::model) fn read(
    engine: &Engine<'_>,
    acts: &mut ActScratch,
    config: &Config,
    encoder: &Encoder,
    input: Input<'_>,
) -> Vec<f32> {
    let d = config.n_embd;
    let n = input.positions(d).expect("the input was checked");
    let inner = encoder.n_head * encoder.head_dim;
    let gated = |layer: &EncoderLayer| match &layer.network {
        Network::Dense(dense) => dense.gate.is_some(),
        Network::Experts(_) => false,
    };
    let mut pass = Pass {
        engine,
        acts,
        config,
        encoder,
        angles: match encoder.places {
            Places::Rotated {
                dims, base, scale, ..
            } => rotary_angles(dims, base, scale, n),
            _ => Vec::new(),
        },
        q: vec![0.0; n * inner],
        k: vec![0.0; n * inner],
        v: vec![0.0; n * inner],
        attended: vec![0.0; n * inner],
        gate: vec![0.0; n * encoder.n_ff],
        up: match encoder.layers.iter().any(gated) {
            true => vec![0.0; n * encoder.n_ff],
            false => Vec::new(),
        },
        slots: Slots::new(engine.pool.threads()),
    };
    let mut x = embeddings(engine, pass.acts, config, encoder, input, n);
    // What a half of a block reads or puts out.
    let mut h = vec![0.0; n * d];
    let (kernels, pool) = (engine.kernels, engine.pool);
    let normalized = |x: &[f32], norm: &Norm, out: &mut [f32]| {
        normalize_rows(kernels, pool, config, x, norm, out);
    };
    let blocks = encoder.layers.iter().cycle().take(encoder.runs);
    for (index, layer) in blocks.enumerate() {
        if encoder.pre_norms {
            normalized(&x, &layer.attn_norm, &mut h);
            pass.attention(index, layer, None, &mut h);
            add(&mut x, &h);
            normalized(&x, &layer.ffn_norm, &mut h);
            if let Some(conv) = &layer.conv {
                convolve(engine, conv, &mut h);
            }
            pass.network(layer, None, &mut h);
            add(&mut x, &h);
            continue;
        }
        pass.attention(index, layer, Some(&x), &mut h);
        add(&mut h, &x);
        match &layer.attn_norm_2 {
            None => normalized(&h, &layer.attn_norm, &mut x),
            Some(second) => {
                let mut sum = vec![0.0; n * d];
                normalized(&h, &layer.attn_norm, &mut sum);
                add(&mut sum, &x);
                normalized(&sum, second, &mut x);
            }
        }
        pass.network(layer, Some(&x), &mut h);
        add(&mut h, &x);
        normalized(&h, &layer.ffn_norm, &mut x);
    }
    match &encoder.output_norm {
        Some(norm) => {
            normalized(&x, norm, &mut h);
            h
        }
        None => x,
    }
}

/// `x += other`.
fn add(x: &mut [f32], other: &[f32]) {
    x.iter_mut().zip(other).for_each(|(a, b)| *a += b);
}

/// One reading of an input.
struct Pass<'a> {
    engine: &'a Engine<'a>,
    acts: &'a mut ActScratch,
    config: &'a Config,
    encoder: &'a Encoder,
    /// `(cos, sin)` of each rotated pair, for every position. Empty for
    /// encoders that do not rotate.
    angles: Vec<f32>,
    /// The queries, keys and values of every token, heads side by side, and
    /// what they attended to.
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attended: Vec<f32>,
    /// The gates and up projections of the networks. An activation without
    /// a gate runs in the place of the gates.
    gate: Vec<f32>,
    up: Vec<f32>,
    slots: Slots,
}

/// Queries that a thread attends with at once. Enough that the keys and
/// values, which it first puts side by side, cost little next to them.
const QUERIES: usize = 32;

/// Attention over fewer multiply-adds than this runs on the calling thread.
const INLINE_ATTENTION_WORK: usize = 64 * 1024;

/// What a thread works with while it attends.
#[derive(Default)]
struct Slot {
    /// One head's keys and values, position after position, and which head's
    /// they are.
    head: Option<usize>,
    keys: Vec<f32>,
    values: Vec<f32>,
    /// A few queries of that head, scaled, their scores and results.
    queries: Vec<f32>,
    scores: Vec<f32>,
    results: Vec<f32>,
}

/// One slot per thread.
struct Slots(Vec<UnsafeCell<Slot>>);

// SAFETY: the thread pool hands each slot index to one thread at a time, and
// a slot's buffers are only reached through that index.
unsafe impl Sync for Slots {}

impl Slots {
    fn new(threads: usize) -> Slots {
        Slots((0..threads).map(|_| UnsafeCell::default()).collect())
    }
}

/// The input of the first block: token, type and position embeddings,
/// normalized where the model does that, and `n` rows of them.
pub(super) fn embeddings(
    engine: &Engine<'_>,
    acts: &mut ActScratch,
    config: &Config,
    encoder: &Encoder,
    input: Input<'_>,
    n: usize,
) -> Vec<f32> {
    let (map, d) = (engine.map, config.n_embd);
    let width = match &encoder.projection {
        Some(projection) => projection.matrix.cols,
        None => d,
    };
    let mut x = vec![0.0f32; n * width];
    let rows = SharedOutput(x.as_mut_ptr());
    engine.pool.ranges(n, 64, &|positions| {
        let mut row = vec![0.0f32; d];
        for position in positions {
            // SAFETY: each position's row, inside `x`, goes to one thread.
            let out = unsafe { rows.slice(position * width, width) };
            match input {
                Input::Tokens(tokens) => {
                    let token = tokens[position] as usize;
                    let whole = if width == d { &mut *out } else { &mut row };
                    read_row(map, &encoder.token_embd, token, whole);
                    let (kernels, scales) = (engine.kernels, engine.scales);
                    engine.adapters.embed(kernels, scales, token, whole);
                    if width < d {
                        out.copy_from_slice(&row[..width]);
                    }
                }
                Input::Embeddings(rows) => out.copy_from_slice(&rows[position * d..][..width]),
            }
            if let Some(token_type) = &encoder.token_type {
                add(out, token_type);
            }
            if let Places::Learned(positions) = &encoder.places {
                read_row(map, positions, position, &mut row[..width]);
                add(out, &row);
            }
        }
    });
    if let Some(norm) = &encoder.embd_norm {
        let mut out = vec![0.0; x.len()];
        let (kernels, pool) = (engine.kernels, engine.pool);
        match width == d {
            true => normalize_rows(kernels, pool, config, &x, norm, &mut out),
            false => normalize_all(engine, config, &x, norm, width, &mut out),
        }
        x = out;
    }
    if let Some(projection) = &encoder.projection {
        let mut out = vec![0.0; n * d];
        let mut targets = [Target::new(projection, &mut out)];
        engine.multiply(acts, &x, width, &mut targets);
        x = out;
    }
    x
}

impl Pass<'_> {
    /// The attention of block `index`. Reads `x`, or `h` without it, and
    /// leaves what it puts out in `h`.
    fn attention(&mut self, index: usize, layer: &EncoderLayer, x: Option<&[f32]>, h: &mut [f32]) {
        let (encoder, engine, d) = (self.encoder, self.engine, self.config.n_embd);
        let inner = encoder.n_head * encoder.head_dim;
        let mut targets = [
            Target::new(&layer.q, &mut self.q),
            Target::new(&layer.k, &mut self.k),
            Target::new(&layer.v, &mut self.v),
        ];
        engine.multiply(self.acts, x.unwrap_or(h), d, &mut targets);
        for (rows, norm) in [(&mut self.q, &layer.q_norm), (&mut self.k, &layer.k_norm)] {
            if let Some(norm) = norm {
                let mut out = vec![0.0; rows.len()];
                normalize_all(engine, self.config, rows, norm, inner, &mut out);
                *rows = out;
            }
        }
        if let Places::Rotated { dims, rope, .. } = encoder.places {
            let head_dim = encoder.head_dim;
            for rows in [&mut self.q, &mut self.k] {
                for (row, angles) in rows
                    .chunks_exact_mut(inner)
                    .zip(self.angles.chunks_exact(dims.max(1)))
                {
                    for head in row.chunks_exact_mut(head_dim) {
                        rotate(&mut head[..dims], angles, rope);
                    }
                }
            }
        }
        self.attend(index);
        let mut out = [Target::new(&layer.out, h)];
        engine.multiply(self.acts, &self.attended, inner, &mut out);
    }

    /// Scores every token's query against every token's key, head by head,
    /// and sums the values with what the softmax makes of the scores.
    ///
    /// The unit of work is a few queries of one head.
    fn attend(&mut self, index: usize) {
        let (encoder, engine) = (self.encoder, self.engine);
        let (n_head, head_dim) = (encoder.n_head, encoder.head_dim);
        let (kernels, inner) = (engine.kernels, n_head * head_dim);
        let n = self.q.len() / inner;
        let blocks = n.div_ceil(QUERIES);
        let distances = match encoder.places {
            Places::Distances => encoder.distances(index),
            _ => None,
        };
        let output = SharedOutput(self.attended.as_mut_ptr());
        let (q, k, v, slots) = (&self.q, &self.k, &self.v, &self.slots);
        // One head of every row, position after position.
        let gather = |rows: &[f32], head: usize, out: &mut Vec<f32>| {
            out.clear();
            for row in rows.chunks_exact(inner) {
                out.extend_from_slice(&row[head * head_dim..(head + 1) * head_dim]);
            }
        };
        for slot in &slots.0 {
            // SAFETY: no thread attends before the units run below.
            unsafe { (*slot.get()).head = None };
        }
        let unit = |unit: usize, slot: usize| {
            let (head, block) = (unit / blocks, unit % blocks);
            let first = block * QUERIES;
            let tokens = first..n.min(first + QUERIES);
            // SAFETY: this thread is the only user of its slot.
            let slot = unsafe { &mut *slots.0[slot].get() };
            if slot.head != Some(head) {
                gather(k, head, &mut slot.keys);
                gather(v, head, &mut slot.values);
                slot.head = Some(head);
            }
            // Scaling the queries once is cheaper than scaling every score.
            slot.queries.clear();
            for row in q[tokens.start * inner..tokens.end * inner].chunks_exact(inner) {
                let query = &row[head * head_dim..(head + 1) * head_dim];
                let scaled = query.iter().map(|value| value * encoder.scale);
                slot.queries.extend(scaled);
            }
            slot.scores.clear();
            slot.scores.resize(tokens.len() * n, 0.0);
            kernels.dot_rows(&slot.queries, &slot.keys, head_dim, &mut slot.scores, n);
            for (token, scores) in tokens.clone().zip(slot.scores.chunks_exact_mut(n)) {
                if let Places::Sloped { slopes, .. } = &encoder.places {
                    take_slope(scores, 0, token, slopes[head]);
                }
                if let Some(distances) = distances {
                    distances.add(head, token, 0, scores);
                }
                kernels.softmax(scores);
            }
            slot.results.clear();
            slot.results.resize(tokens.len() * head_dim, 0.0);
            kernels.mix_rows(&slot.scores, &slot.values, head_dim, &mut slot.results, n);
            for (token, result) in tokens.zip(slot.results.chunks_exact(head_dim)) {
                // SAFETY: the output has a row for every token, and this
                // unit is the only writer of this head of these tokens.
                let out = unsafe { output.slice(token * inner + head * head_dim, head_dim) };
                out.copy_from_slice(result);
            }
        };
        let units = n_head * blocks;
        if 2 * n * n * inner <= INLINE_ATTENTION_WORK {
            (0..units).for_each(|index| unit(index, 0));
        } else {
            engine.pool.run_slotted(units, &unit);
        }
    }

    /// The network of a block. Reads `x`, or `h` without it, and leaves what
    /// it puts out in `h`.
    fn network(&mut self, layer: &EncoderLayer, x: Option<&[f32]>, h: &mut [f32]) {
        let dense = match &layer.network {
            Network::Dense(dense) => dense,
            Network::Experts(experts) => return self.experts(experts, x, h),
        };
        let (encoder, engine, d) = (self.encoder, self.engine, self.config.n_embd);
        let n_ff = encoder.n_ff;
        let source = x.unwrap_or(h);
        match &dense.gate {
            Some(gate) => {
                let mut targets = [
                    Target::new(gate, &mut self.gate),
                    Target::new(&dense.up, &mut self.up),
                ];
                engine.multiply(self.acts, source, d, &mut targets);
                let activation = encoder.activation;
                apply_gate(
                    engine.kernels,
                    engine.pool,
                    activation,
                    &mut self.gate,
                    &mut self.up,
                );
            }
            None => {
                let mut targets = [Target::new(&dense.up, &mut self.gate)];
                engine.multiply(self.acts, source, d, &mut targets);
                activate(engine, encoder.activation, &mut self.gate);
            }
        }
        let mut out = [Target::new(&dense.down, h)];
        engine.multiply(self.acts, &self.gate, n_ff, &mut out);
    }

    /// A mixture of experts in the place of a network. The router picks a
    /// few experts for each token, and their outputs are summed with the
    /// router's weights. All the tokens of an expert are multiplied at once.
    fn experts(&mut self, w: &Experts, x: Option<&[f32]>, h: &mut [f32]) {
        let (engine, d) = (self.engine, self.config.n_embd);
        let routing = self.encoder.routing.expect("a block with experts has it");
        let n_ff = w.up.rows;
        let source = x.unwrap_or(h);
        let rows = source.len() / d;
        let mut scores = vec![0.0; rows * routing.count];
        let mut targets = [Target::new(&w.router, &mut scores)];
        engine.multiply(self.acts, source, d, &mut targets);
        let (mut taken, mut chosen) = (Vec::new(), Vec::new());
        for row in scores.chunks_exact_mut(routing.count) {
            let (kernels, taken) = (engine.kernels, &mut taken);
            choose(kernels, &routing, None, None, row, taken, &mut chosen);
        }
        let (count, used) = (routing.count, routing.used);
        let (mut places, mut pairs) = (Vec::new(), Vec::new());
        let groups = group_by_expert(&chosen, count, used, &mut places, &mut pairs);
        let mut inputs = Vec::with_capacity(pairs.len() * d);
        for &(row, _) in &pairs {
            inputs.extend_from_slice(&source[row * d..(row + 1) * d]);
        }
        let mut up = vec![0.0; pairs.len() * n_ff];
        multiply_by_experts(engine, self.acts, &w.up, &groups, &inputs, &mut up);
        activate(engine, self.encoder.activation, &mut up);
        let mut out = vec![0.0; pairs.len() * d];
        multiply_by_experts(engine, self.acts, &w.down, &groups, &up, &mut out);
        h.fill(0.0);
        for (&(row, weight), output) in pairs.iter().zip(out.chunks_exact(d)) {
            for (value, x) in h[row * d..(row + 1) * d].iter_mut().zip(output) {
                *value += weight * x;
            }
        }
    }
}

/// A convolution of every channel of `h` over the positions around, as
/// many on both sides. Past the ends there are zeros.
pub(in crate::model) fn convolve(
    engine: &Engine<'_>,
    (kernel, bias): &(Vec<f32>, Vec<f32>),
    h: &mut [f32],
) {
    let d = bias.len();
    let (n, around) = (h.len() / d, kernel.len() / d / 2);
    let x = h.to_vec();
    let out = SharedOutput(h.as_mut_ptr());
    engine.pool.ranges(n, 16, &|range| {
        for position in range {
            // SAFETY: each position's row, inside `h`, goes to one thread.
            let out = unsafe { out.slice(position * d, d) };
            out.copy_from_slice(bias);
            for (tap, weights) in kernel.chunks_exact(d).enumerate() {
                // The first tap is for the position `around` before.
                let from = (position + tap).wrapping_sub(around);
                let row = x.get(from.wrapping_mul(d)..).filter(|_| from < n);
                for ((out, weight), value) in out.iter_mut().zip(weights).zip(row.unwrap_or(&[])) {
                    *out += weight * value;
                }
            }
        }
    });
}

/// Runs an activation that has no gate, against ones.
pub(in crate::model) fn activate(engine: &Engine<'_>, activation: Activation, x: &mut [f32]) {
    const PIECE: usize = 1024;
    let out = SharedOutput(x.as_mut_ptr());
    let len = x.len();
    engine.pool.ranges(len.div_ceil(PIECE), 16, &|pieces| {
        let mut ones = [1.0; PIECE];
        for piece in pieces {
            let size = PIECE.min(len - piece * PIECE);
            // SAFETY: the pieces are disjoint and lie inside `x`.
            let part = unsafe { out.slice(piece * PIECE, size) };
            // A piece this small is not split again.
            apply_gate(
                engine.kernels,
                engine.pool,
                activation,
                part,
                &mut ones[..size],
            );
        }
    });
}

/// [`normalize_rows`] for rows that are `width` wide, such as queries.
fn normalize_all(
    engine: &Engine<'_>,
    config: &Config,
    x: &[f32],
    norm: &Norm,
    width: usize,
    out: &mut [f32],
) {
    for (x, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        normalize(engine.kernels, config, x, norm, out);
    }
}

/// `(cos, sin)` of each rotated pair of a head, for positions `0..n`.
pub(super) fn rotary_angles(dims: usize, base: f32, scale: f32, n: usize) -> Vec<f32> {
    let mut table = Vec::with_capacity(n * dims);
    for position in 0..n {
        for i in 0..dims / 2 {
            let frequency = (base as f64).powf(-2.0 * i as f64 / dims as f64);
            let (sin, cos) = (position as f64 * frequency * scale as f64).sin_cos();
            table.push(cos as f32);
            table.push(sin as f32);
        }
    }
    table
}
