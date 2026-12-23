//! The blocks of Metis 16.
//!
//! Metis carries several residual streams per token. Its blocks run several
//! times, pass after pass, with a cache of their own each time. The two halves
//! of a block, a mixer and experts, read a blend of the streams and write to
//! all of them:
//!
//! ```text
//! h      = norm(sum over streams of read[s] * x[s])
//! x[s]   = sum over streams j of mix[s][j] * x[j] + write[s] * half(h)
//! ```
//!
//! What they blend and mix by are fixed numbers, and each pass has its own.
//!
//! Beside the streams, a token fills a memory on its way through the blocks.
//! Attention blocks and the ends of passes write an entry, a key and a value,
//! made of the mean of the streams and of how experts were chosen last. Every
//! block starts with each stream asking the memory and taking some of what it
//! finds. The memory of one token is of no use to another, so none of it is
//! kept.
//!
//! The experts work in a narrower space. The router reads what they read, and
//! features: the mean of the streams, what the memory had, and which experts
//! were chosen before.

use std::ops::Range;

use super::mamba::MambaScratch;
use super::{
    AttentionScratch, ExpertScratch, LayerRun, Pass, Phase, Query, SharedOutput, Target,
    add_experts, apply_gate, attend, choose, each_row, rms_norm_in_place,
};
use crate::model::config::{Activation, Config, MAX_STREAMS, Mixer};
use crate::model::matmul::TILE_BATCH;
use crate::model::metis::{
    DepthMemory, Features, MetisAttention, MetisExperts, MetisMixer, MetisWeights, Streams,
};
use crate::model::weights::Linear;

/// Buffers of Metis, sized for a full batch. Empty for other models.
#[derive(Default)]
pub(super) struct MetisScratch {
    /// The streams of every token, side by side, and their mean.
    streams: Vec<f32>,
    mean: Vec<f32>,
    /// The mean after the last pass, and how far this pass moved it.
    before: Vec<f32>,
    change: Vec<f32>,
    /// Queries, keys and values, the same of the low-rank map, and what that
    /// is made of.
    qkv: Vec<f32>,
    added: Vec<f32>,
    low: Vec<f32>,
    memory: MemoryScratch,
    /// What the routers read: the input of the experts, then the features.
    routed: Vec<f32>,
    experts: ExpertScratch,
}

/// The memory across depth, and what reading and writing it takes.
#[derive(Default)]
struct MemoryScratch {
    /// The keys and the values of every token's entries, side by side, with
    /// room for `room` of them, of which `held` are there.
    keys: Vec<f32>,
    values: Vec<f32>,
    room: usize,
    held: usize,
    /// What each stream asks and finds, how well the entries fit, and what
    /// the stream takes. Then the mean of that over the streams.
    asked: Vec<f32>,
    found: Vec<f32>,
    fits: Vec<f32>,
    taken: Vec<f32>,
    summary: Vec<f32>,
    /// What is known of each token's routing: a blend of the chosen experts'
    /// vectors, how spread out the choice was, how sure, and whether the last
    /// pass wants to go on.
    meta: Vec<f32>,
    /// What the routers read beside the input, and what that remembers of
    /// earlier choices.
    features: Vec<f32>,
    history: Vec<f32>,
    /// One entry or hidden layer, and the part of it that a map adds.
    sum: Vec<f32>,
    part: Vec<f32>,
}

impl MetisScratch {
    /// Buffers for batches of `batch` tokens.
    pub fn new(config: &Config, batch: usize) -> MetisScratch {
        let (Some(metis), Some(routing)) = (config.metis, config.routing) else {
            return MetisScratch::default();
        };
        let (d, all) = (config.n_embd, metis.streams * config.n_embd);
        let asked = metis.streams * metis.memory;
        let widest = |width: fn(&super::LayerSpec) -> usize| {
            config.layers.iter().map(width).max().unwrap_or(0)
        };
        let qkv = widest(|layer| layer.q_dim() + 2 * layer.kv_dim());
        let attends = |layer: &&super::LayerSpec| layer.mixer == Mixer::Attention;
        let passes = config.n_layer / config.blocks();
        let room = config.layers.iter().filter(attends).count() + passes;
        let (pairs, n_ff) = (batch * routing.used, widest(|layer| layer.n_ff_expert));
        let sizes = [metis.latent, n_ff];
        let zeros = |width: usize| vec![0.0; batch * width];
        MetisScratch {
            streams: zeros(all),
            mean: zeros(d),
            before: zeros(d),
            change: zeros(d),
            qkv: zeros(qkv),
            added: zeros(qkv),
            low: zeros(metis.rank),
            memory: MemoryScratch {
                keys: zeros(room * metis.memory),
                values: zeros(room * metis.memory),
                room,
                held: 0,
                asked: zeros(asked),
                found: zeros(asked),
                fits: Vec::with_capacity(room),
                taken: zeros(all),
                summary: zeros(d),
                meta: zeros(metis.route + 3),
                features: zeros(metis.route),
                history: zeros(metis.route),
                sum: zeros(metis.memory.max(metis.route)),
                part: zeros(metis.memory.max(metis.route)),
            },
            routed: zeros(metis.latent + metis.route),
            experts: ExpertScratch {
                latent: zeros(metis.latent),
                ..ExpertScratch::new(batch * routing.count, pairs, sizes)
            },
        }
    }
}

/// The session's buffers that the blocks share with other models' blocks.
pub(super) struct Buffers<'a> {
    pub h: &'a mut [f32],
    pub attention: &'a mut AttentionScratch,
    pub mamba: &'a mut MambaScratch,
    pub gate: &'a mut [f32],
    pub up: &'a mut [f32],
    pub metis: &'a mut MetisScratch,
}

/// The floats of `rows`, each `width` wide.
fn of(rows: &Range<usize>, width: usize) -> Range<usize> {
    rows.start * width..rows.end * width
}

/// The floats of one row.
fn nth(row: usize, width: usize) -> Range<usize> {
    of(&(row..row + 1), width)
}

/// The mean of the vectors in `x`, each as long as `out`.
fn mean(x: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for x in x.chunks_exact(out.len()) {
        out.iter_mut().zip(x).for_each(|(out, x)| *out += x);
    }
    let share = out.len() as f32 / x.len() as f32;
    out.iter_mut().for_each(|out| *out *= share);
}

/// The length of a vector over the root of its width.
fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32).sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Replaces the streams in `x` by what `mix` makes of them, with as much of
/// `update` as `write` says.
fn write_row(x: &mut [f32], update: &[f32], mix: &[f32], write: &[f32]) {
    /// Elements of every stream that are mixed at once.
    const BLOCK: usize = 64;
    let (n, d) = (write.len(), update.len());
    let mut old = [0.0f32; MAX_STREAMS * BLOCK];
    for first in (0..d).step_by(BLOCK) {
        let part = first..(first + BLOCK).min(d);
        for (old, x) in old.chunks_exact_mut(BLOCK).zip(x.chunks_exact(d)) {
            old[..part.len()].copy_from_slice(&x[part.clone()]);
        }
        let streams = x.chunks_exact_mut(d).zip(mix.chunks_exact(n)).zip(write);
        for ((x, mix), write) in streams {
            let x = &mut x[part.clone()];
            for (x, update) in x.iter_mut().zip(&update[part.clone()]) {
                *x = write * update;
            }
            for (old, share) in old.chunks_exact(BLOCK).zip(mix) {
                x.iter_mut().zip(old).for_each(|(x, old)| *x += share * old);
            }
        }
    }
}

/// How spread out the scores of one row are, as the entropy of their softmax,
/// and the largest share. The scores are replaced by the shares.
fn spread(kernels: &crate::kernels::Kernels, scores: &mut [f32]) -> (f32, f32) {
    kernels.softmax(scores);
    let terms = scores.iter().map(|p| p * p.clamp(1e-9, 1.0).ln());
    let most = scores.iter().copied().fold(0.0, f32::max);
    (-terms.sum::<f32>(), most)
}

impl Pass<'_, '_> {
    /// Runs every block on the embeddings in `x`, and leaves the mean of the
    /// streams of the `wanted` rows there.
    pub(super) fn metis(
        &mut self,
        w: &MetisWeights,
        x: &mut [f32],
        mut buffers: Buffers<'_>,
        wanted: Range<usize>,
    ) {
        let config = self.config;
        let (d, all) = (config.n_embd, w.streams.len());
        let batch = 0..self.count;
        let s = &mut *buffers.metis;
        let rows = s.streams.chunks_exact_mut(all).zip(x.chunks_exact(d));
        for (streams, x) in rows.take(self.count) {
            for (stream, start) in streams.chunks_exact_mut(d).zip(w.streams.chunks_exact(d)) {
                for ((out, x), start) in stream.iter_mut().zip(x).zip(start) {
                    *out = x + start;
                }
            }
        }
        s.mean_of(&batch, d);
        s.before[of(&batch, d)].copy_from_slice(&s.mean[of(&batch, d)]);
        s.memory.held = 0;
        s.memory.history.fill(0.0);
        s.memory.meta.fill(0.0);

        for (index, spec) in config.layers.iter().enumerate() {
            // Every block keeps a state, so all rows matter up to the last.
            let last = index + 1 == config.n_layer;
            let active = match last {
                true => wanted.clone(),
                false => batch.clone(),
            };
            let run = LayerRun {
                index,
                spec,
                inputs: batch.clone(),
                active,
            };
            self.metis_block(w, &run, &mut buffers);
            if (index + 1) % w.layers.len() == 0 && !run.active.is_empty() {
                self.recall(&w.memory, &run.active, buffers.metis);
                if !last {
                    self.metis_pass_end(w, &run.active, buffers.metis);
                }
            }
        }
        let s = &mut *buffers.metis;
        s.mean_of(&wanted, d);
        x[of(&wanted, d)].copy_from_slice(&s.mean[of(&wanted, d)]);
        self.lap(Phase::Norm);
    }

    /// One block of one pass.
    fn metis_block(&mut self, w: &MetisWeights, run: &LayerRun, b: &mut Buffers<'_>) {
        let (d, all) = (self.config.n_embd, w.streams.len());
        let (pass, block) = (run.index / w.layers.len(), run.index % w.layers.len());
        let (layer, active) = (&w.layers[block], &run.active);

        // What the routers read is of the streams as the block finds them.
        let s = &mut *b.metis;
        let found = self.recall(&w.memory, &run.inputs, s);
        if !active.is_empty() {
            s.mean_of(active, d);
            let m = &mut s.memory;
            let summary = found.then_some(&m.summary[of(active, d)]);
            let history = &m.history[of(active, w.features.bias.len())];
            let inputs = [Some(&s.mean[of(active, d)]), summary, None, Some(history)];
            let out = &mut m.features[of(active, w.features.bias.len())];
            self.add_up(&w.features, inputs, &mut m.part, out);
            out.iter_mut().for_each(|value| *value = value.tanh());
        }
        self.lap(Phase::FeedForwardUp);

        let h = &mut b.h[of(&run.inputs, d)];
        self.read_streams(&layer.attn, pass, &s.streams[of(&run.inputs, all)], h);
        self.lap(Phase::Norm);
        match &layer.mixer {
            MetisMixer::Attention(weights) => self.metis_attention(run, weights, pass, b),
            MetisMixer::Mamba(weights) => self.mamba(run, weights, b.h, b.mamba),
        }
        if active.is_empty() {
            return;
        }
        let (s, h) = (&mut *b.metis, &mut b.h[..active.len() * d]);
        let streams = &mut s.streams[of(active, all)];
        self.write_streams(&layer.attn, pass, streams, h);
        self.read_streams(&layer.ffn, pass, streams, h);
        self.lap(Phase::Norm);
        // The router's certainty goes into what the memory is given.
        let writes = matches!(layer.mixer, MetisMixer::Attention(_));
        let told = writes || block + 1 == w.layers.len();
        self.metis_experts(run, &layer.experts, told, b);
        let (s, h) = (&mut *b.metis, &b.h[..active.len() * d]);
        self.write_streams(&layer.ffn, pass, &mut s.streams[of(active, all)], h);
        self.lap(Phase::Norm);

        let m = &mut s.memory;
        let route = w.features.bias.len();
        let metas = m.meta[of(active, route + 3)].chunks_exact(route + 3);
        let histories = m.history[of(active, route)].chunks_exact_mut(route);
        for (history, meta) in histories.zip(metas) {
            for (value, new) in history.iter_mut().zip(meta) {
                *value = 0.5 * *value + 0.5 * new;
            }
        }
        if writes {
            self.remember(&w.memory, active, s);
        }
    }

    /// What half of a block reads of the streams: a blend of them, through
    /// a norm.
    fn read_streams(&self, w: &Streams, pass: usize, streams: &[f32], out: &mut [f32]) {
        let (kernels, d, eps) = (
            self.engine.kernels,
            self.config.n_embd,
            self.config.norm_eps,
        );
        let rows = out.len() / d;
        let all = streams.len() / rows.max(1);
        let read = &w.read[nth(pass, all / d)];
        let out = SharedOutput(out.as_mut_ptr());
        each_row(self.engine.pool, rows, all, &|row| {
            // SAFETY: `out` holds `rows` rows, and each goes to one thread.
            let out = unsafe { out.slice(row * d, d) };
            out.fill(0.0);
            let streams = streams[nth(row, all)].chunks_exact(d);
            for (stream, share) in streams.zip(read) {
                kernels.axpy(*share, stream, out);
            }
            rms_norm_in_place(kernels, out, &w.norm, eps);
        });
    }

    /// Mixes the streams, and adds half of a block's output to them.
    fn write_streams(&self, w: &Streams, pass: usize, streams: &mut [f32], update: &[f32]) {
        let d = self.config.n_embd;
        let rows = update.len() / d;
        let all = streams.len() / rows.max(1);
        let n = all / d;
        let mix = &w.mix[nth(pass, n * n)];
        let write = &w.write[nth(pass, n)];
        let streams = SharedOutput(streams.as_mut_ptr());
        each_row(self.engine.pool, rows, all, &|row| {
            // SAFETY: the streams are those of `rows` rows, and each row goes
            // to one thread.
            let streams = unsafe { streams.slice(row * all, all) };
            write_row(streams, &update[nth(row, d)], mix, write);
        });
    }

    /// Has every stream of `rows` ask the memory, and take what its gate lets
    /// through. The mean of what they were offered goes to the summary. False
    /// when the memory is empty.
    fn recall(&mut self, w: &DepthMemory, rows: &Range<usize>, s: &mut MetisScratch) -> bool {
        let m = &mut s.memory;
        if m.held == 0 {
            return false;
        }
        let (kernels, d) = (self.engine.kernels, self.config.n_embd);
        let (n, width) = (w.gate_bias.len(), w.key.rows);
        let streams = &mut s.streams[of(rows, n * d)];
        let asked = &mut m.asked[of(rows, n * width)];
        let found = &mut m.found[of(rows, n * width)];
        self.multiply_streams(streams, n, &w.query, asked);
        let scale = 1.0 / (width as f32).sqrt();
        let each = asked.chunks_exact(n * width);
        for ((row, asked), found) in rows
            .clone()
            .zip(each)
            .zip(found.chunks_exact_mut(n * width))
        {
            let first = row * m.room * width;
            let entries = first..first + m.held * width;
            let (keys, values) = (&m.keys[entries.clone()], &m.values[entries]);
            for (query, found) in asked.chunks_exact(width).zip(found.chunks_exact_mut(width)) {
                m.fits.clear();
                let keys = keys.chunks_exact(width);
                m.fits
                    .extend(keys.map(|key| kernels.dot(query, key) * scale));
                kernels.softmax(&mut m.fits);
                found.fill(0.0);
                for (share, value) in m.fits.iter().zip(values.chunks_exact(width)) {
                    kernels.axpy(*share, value, found);
                }
            }
        }
        let taken = &mut m.taken[of(rows, n * d)];
        self.multiply_streams(found, n, &w.out, taken);
        let summaries = m.summary[of(rows, d)].chunks_exact_mut(d);
        let each = streams
            .chunks_exact_mut(n * d)
            .zip(taken.chunks_exact(n * d));
        for ((streams, taken), summary) in each.zip(summaries) {
            mean(taken, summary);
            let gates = w.gate.chunks_exact(d).zip(&w.gate_bias);
            let each = streams.chunks_exact_mut(d).zip(taken.chunks_exact(d));
            for ((stream, taken), (gate, bias)) in each.zip(gates) {
                let gate = sigmoid(kernels.dot(stream, gate) + bias);
                kernels.axpy(gate, taken, stream);
            }
        }
        self.lap(Phase::Norm);
        true
    }

    /// Multiplies the `n` vectors of every row in `x`.
    ///
    /// Many vectors take another route through the multiply, which rounds in
    /// another way. A few rows with `n` each are not to take it, or what a
    /// token gets would depend on how many others are computed with it.
    fn multiply_streams(&mut self, x: &[f32], n: usize, linear: &Linear, out: &mut [f32]) {
        let (cols, width) = (linear.matrix.cols, n * linear.rows);
        if self.engine.tiles && out.len() / width >= TILE_BATCH {
            return self.multiply(x, cols, &mut [Target::new(linear, out)]);
        }
        let rows = out.chunks_exact_mut(width).enumerate();
        let mut targets: Vec<Target> = rows
            .map(|(row, out)| Target {
                linear,
                out,
                inputs: Some(nth(row, n)),
            })
            .collect();
        self.multiply(x, cols, &mut targets);
    }

    /// Adds an entry to the memory of `rows`, of their streams as they are
    /// and of what is known of their routing.
    fn remember(&mut self, w: &DepthMemory, rows: &Range<usize>, s: &mut MetisScratch) {
        s.mean_of(rows, self.config.n_embd);
        let m = &mut s.memory;
        let (d, width, known) = (self.config.n_embd, w.key.rows, w.meta.matrix.cols);
        let len = rows.len() * width;
        let (sum, part) = (&mut m.sum[..len], &mut m.part[..len]);
        let state = &s.mean[of(rows, d)];
        self.multiply(state, d, &mut [Target::new(&w.state, &mut *sum)]);
        let meta = &m.meta[of(rows, known)];
        self.multiply(meta, known, &mut [Target::new(&w.meta, &mut *part)]);
        let bias = &w.entry_bias[nth(m.held, width)];
        for (sum, part) in sum.chunks_exact_mut(width).zip(part.chunks_exact(width)) {
            for ((sum, part), bias) in sum.iter_mut().zip(part).zip(bias) {
                *sum += part + bias;
            }
        }
        for (map, entries) in [(&w.key, &mut m.keys), (&w.value, &mut m.values)] {
            self.multiply(sum, width, &mut [Target::new(map, &mut *part)]);
            for (row, part) in rows.clone().zip(part.chunks_exact(width)) {
                let at = (row * m.room + m.held) * width;
                entries[at..at + width].copy_from_slice(part);
            }
        }
        m.held += 1;
        self.lap(Phase::Norm);
    }

    /// What the end of a pass leaves for the next one: how sure the model is
    /// to go on, an entry in the memory, and the mean of the streams.
    fn metis_pass_end(&mut self, w: &MetisWeights, rows: &Range<usize>, s: &mut MetisScratch) {
        let (d, route) = (self.config.n_embd, w.features.bias.len());
        let limit = self.config.metis.map_or(0.0, |metis| metis.limit);
        s.mean_of(rows, d);
        let (state, before) = (&s.mean[of(rows, d)], &s.before[of(rows, d)]);
        let change = &mut s.change[of(rows, d)];
        for ((change, state), before) in change.iter_mut().zip(state).zip(before) {
            *change = state - before;
        }
        let m = &mut s.memory;
        let summary = &m.summary[of(rows, d)];
        let history = &m.history[of(rows, route)];
        let inputs = [Some(state), Some(summary), Some(&*change), Some(history)];
        let features = &mut m.features[of(rows, route)];
        self.add_up(&w.features, inputs, &mut m.part, features);
        features.iter_mut().for_each(|value| *value = value.tanh());
        let inputs = [Some(state), Some(summary), Some(&*change), Some(&*features)];
        let hidden = &mut m.sum[..rows.len() * route];
        self.add_up(&w.hidden, inputs, &mut m.part, hidden);
        hidden
            .iter_mut()
            .for_each(|value| *value *= sigmoid(*value));
        let logits = &mut m.part[..rows.len()];
        self.multiply(hidden, route, &mut [Target::new(&w.going_on, &mut *logits)]);
        let moved = state.chunks_exact(d).zip(change.chunks_exact(d));
        let metas = m.meta[of(rows, route + 3)].chunks_exact_mut(route + 3);
        for ((logit, (state, change)), meta) in logits.iter().zip(moved).zip(metas) {
            let moved = (rms(change) / rms(state).max(1e-6)).tanh() - 0.5;
            meta[route + 2] = sigmoid((logit + moved).clamp(-limit, limit));
        }
        s.before[of(rows, d)].copy_from_slice(&s.mean[of(rows, d)]);
        self.remember(&w.memory, rows, s);
    }

    /// Adds up what the maps make of their inputs, where there are some, and
    /// the bias.
    fn add_up(
        &mut self,
        w: &Features,
        inputs: [Option<&[f32]>; 4],
        part: &mut [f32],
        out: &mut [f32],
    ) {
        let part = &mut part[..out.len()];
        out.fill(0.0);
        for (map, input) in w.maps.iter().zip(inputs) {
            if let Some(input) = input {
                self.multiply(input, map.matrix.cols, &mut [Target::new(map, &mut *part)]);
                out.iter_mut()
                    .zip(&*part)
                    .for_each(|(out, part)| *out += part);
            }
        }
        for row in out.chunks_exact_mut(w.bias.len()) {
            row.iter_mut().zip(&w.bias).for_each(|(out, b)| *out += b);
        }
    }

    /// Attention without positions. Reads the normalized inputs in `h` and
    /// leaves the output for the active rows at the start of `h`.
    fn metis_attention(
        &mut self,
        run: &LayerRun,
        w: &MetisAttention,
        pass: usize,
        b: &mut Buffers<'_>,
    ) {
        let (d, spec, n_active) = (self.config.n_embd, run.spec, run.active.len());
        let (q_dim, kv_dim, rank) = (spec.q_dim(), spec.kv_dim(), w.low.rows);
        let width = q_dim + 2 * kv_dim;
        let (count, a, s) = (self.count, &mut *b.attention, &mut *b.metis);
        let qkv = &mut s.qkv[..count * width];
        let added = &mut s.added[..count * width];
        let low = &mut s.low[..count * rank];
        let mut targets = [
            Target::new(&w.qkv, &mut *qkv),
            Target::new(&w.low, &mut *low),
        ];
        self.multiply(&b.h[..count * d], d, &mut targets);
        self.multiply(low, rank, &mut [Target::new(&w.high, &mut *added)]);
        self.engine.kernels.axpy(w.gates[pass], added, qkv);
        self.lap(Phase::Project);

        for part in self.parts.iter_mut() {
            for token in part.rows.clone() {
                let row = &qkv[nth(token, width)];
                let (key, value) = row[q_dim..].split_at(kv_dim);
                let position = part.position(token);
                part.context.kv.write(run.index, position, key, value);
            }
        }
        let q = &mut a.q[..n_active * q_dim];
        let rows = qkv[of(&run.active, width)].chunks_exact(width);
        for (q, row) in q.chunks_exact_mut(q_dim).zip(rows) {
            q.copy_from_slice(&row[..q_dim]);
        }
        if n_active == 0 {
            return;
        }
        let query = Query::plain(q, run.active.start);
        let out = &mut a.attended[..n_active * q_dim];
        let (engine, parts) = (&self.engine, &*self.parts);
        attend(engine, parts, run.index, spec, &query, &a.slots, out);
        self.lap(Phase::Attention);
        let projected = &mut b.h[..n_active * d];
        self.multiply(out, q_dim, &mut [Target::new(&w.out, projected)]);
        self.lap(Phase::AttentionOut);
    }

    /// The experts. Replaces the rows at the start of `h`, which are the
    /// active ones, with their output. Keeps what is known of the choice, and
    /// with `told` also how sure it was.
    fn metis_experts(&mut self, run: &LayerRun, w: &MetisExperts, told: bool, b: &mut Buffers<'_>) {
        let (config, kernels, pool) = (self.config, self.engine.kernels, self.engine.pool);
        let routing = config.routing.expect("Metis has experts");
        let experts = &w.experts;
        let space = experts.latent.as_ref().expect("bound with the experts");
        let (d, width, rows) = (config.n_embd, experts.width(), run.active.len());
        let both = experts.router.matrix.cols;
        let route = both - width;
        let h = &mut b.h[..rows * d];
        let (m, s) = (&mut b.metis.memory, &mut b.metis.experts);

        // The experts use the rest of the scratch while they run.
        let mut buffer = std::mem::take(&mut s.latent);
        let latent = &mut buffer[..rows * width];
        self.multiply(h, d, &mut [Target::new(&space.down, &mut *latent)]);
        let routed = &mut b.metis.routed[..rows * both];
        let features = m.features[of(&run.active, route)].chunks_exact(route);
        let inputs = latent.chunks_exact(width).zip(features);
        for (row, (latent, features)) in routed.chunks_exact_mut(both).zip(inputs) {
            row[..width].copy_from_slice(latent);
            row[width..].copy_from_slice(features);
        }
        let scores = &mut s.scores[..rows * routing.count];
        let mut targets = [Target::new(&experts.router, &mut *scores)];
        self.multiply(routed, both, &mut targets);
        s.chosen.clear();
        for row in scores.chunks_exact_mut(routing.count) {
            let bias = experts.choice_bias.as_deref();
            let taken = &mut s.taken;
            choose(kernels, &routing, bias, None, row, taken, &mut s.chosen);
        }
        let metas = m.meta[of(&run.active, route + 3)].chunks_exact_mut(route + 3);
        let choices = s.chosen.chunks_exact(routing.used);
        let each = scores.chunks_exact_mut(routing.count).zip(choices);
        for (meta, (scores, chosen)) in metas.zip(each) {
            meta[..route].fill(0.0);
            for &(expert, weight) in chosen {
                let identity = &w.identities[nth(expert, route)];
                kernels.axpy(weight, identity, &mut meta[..route]);
            }
            if told {
                (meta[route], meta[route + 1]) = spread(kernels, scores);
            }
        }
        self.run_experts(experts, run.spec, routing.used, latent, s);

        // The network beside them, then all of it together and back.
        let n_shared = w.shared[0].rows;
        let gate = &mut b.gate[..rows * n_shared];
        let up = &mut b.up[..rows * n_shared];
        let [of_gate, of_up, of_down] = &w.shared;
        let mut targets = [
            Target::new(of_gate, &mut *gate),
            Target::new(of_up, &mut *up),
        ];
        self.multiply(latent, width, &mut targets);
        self.lap(Phase::FeedForwardUp);
        apply_gate(kernels, pool, Activation::Silu, gate, up);
        self.lap(Phase::Activation);
        self.multiply(gate, n_shared, &mut [Target::new(of_down, &mut *latent)]);
        add_experts(pool, latent, width, s);
        self.multiply(latent, width, &mut [Target::new(&space.up, h)]);
        s.latent = buffer;
        self.lap(Phase::FeedForwardDown);
    }
}

impl MetisScratch {
    /// Takes the mean of the streams of `rows`.
    fn mean_of(&mut self, rows: &Range<usize>, d: usize) {
        let all = self.streams.len() / (self.mean.len() / d).max(1);
        let means = self.mean[of(rows, d)].chunks_exact_mut(d);
        let streams = self.streams[of(rows, all)].chunks_exact(all);
        for (out, streams) in means.zip(streams) {
            mean(streams, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_mixed_from_what_they_were() {
        // Three streams, wider than the blocks they are mixed in.
        let (n, d) = (3, 150);
        let old: Vec<f32> = (0..n * d).map(|i| (i as f32 * 0.37).sin()).collect();
        let update: Vec<f32> = (0..d).map(|i| (i as f32 * 0.11).cos()).collect();
        let mix = [0.5, 0.25, 0.25, -1.0, 2.0, 0.0, 0.125, 0.0, 1.0];
        let write = [1.0, 0.5, -0.25];
        let mut x = old.clone();
        write_row(&mut x, &update, &mix, &write);
        for s in 0..n {
            for i in 0..d {
                let mixed: f32 = (0..n).map(|j| mix[s * n + j] * old[j * d + i]).sum();
                let expected = mixed + write[s] * update[i];
                assert!((x[s * d + i] - expected).abs() < 1e-5, "stream {s}, {i}");
            }
        }
    }

    #[test]
    fn a_mean_is_of_all_the_streams() {
        let mut out = [0.0; 2];
        mean(&[1.0, 2.0, 3.0, 4.0, 8.0, 0.0], &mut out);
        assert_eq!(out, [4.0, 2.0]);
        assert_eq!(rms(&[3.0, -3.0]), 3.0);
    }

    #[test]
    fn an_even_choice_is_the_most_spread_out() {
        let kernels = crate::kernels::scalar();
        let (even, most) = spread(kernels, &mut [0.3; 4]);
        assert!((even - 4f32.ln()).abs() < 1e-5 && (most - 0.25).abs() < 1e-6);
        let (sure, most) = spread(kernels, &mut [0.0, 40.0, 0.0, 0.0]);
        assert!(sure.abs() < 1e-5 && (most - 1.0).abs() < 1e-6);
    }
}
