//! The attention of DeepSeek V4 and V4.1, over a window of positions and
//! over rows that stand for blocks of them.
//!
//! Each position keeps one row for all heads, which is key and value in one.
//! Only those of the last few positions are read. What came before is in
//! rows that each stand for a block of positions, pooled from it as
//! `forward/pool.rs` does. A token attends to both kinds at once:
//!
//! ```text
//! q    = [norm](norm(h * Wqa) * Wqb)     every head's, its end rotated
//! row  = norm(h * Wkv)                   one for all heads, its end rotated
//! a    = softmax(q . rows, sink) . rows  the window, then the blocks
//! out  = (a rotated back, in groups of heads, * Woa) * Wob
//! ```
//!
//! A row is the value too, so what a head gets is rotated by the positions
//! of the rows. It is rotated back by the token's own.
//!
//! V4 has layers with blocks of 4 and of 128 positions. In the first kind an
//! indexer chooses the rows that a token attends to, in the second it
//! attends to all of them. V4.1 has blocks of 2 positions, or of 1. A layer
//! makes their rows for the layers after it as well, and one layer's choice
//! of rows serves several. The choices after a certain layer are limited to
//! stretches of rows, those that hold the best ones by that layer's scores.

use super::indexer::{Choice, IndexerScratch, Selection};
use super::mla::{HeadBuffers, gather_by_token, per_head_multiply};
use super::pool::Blocks;
use super::rows::{Seen, SharedQuery, attend_rows};
use super::{
    AttentionScratch, LayerRun, Part, Pass, Phase, Slots, part_of, rms_norm_in_place,
    rms_norm_unit, rotate,
};
use crate::model::blocks::{CompressWeights, IndexRows, IndexerQueries, PoolWeights};
use crate::model::config::{BlockRows, Indexer, POOL_FLOATS};
use crate::model::matmul::Target;
use crate::model::rope::rotate_back;

/// Buffers of these layers, empty until there is one.
#[derive(Default)]
pub(super) struct CompressScratch {
    /// Each active token's compressed query.
    compressed: Vec<f32>,
    /// What every token has for rows of blocks, and for their index keys.
    values: Vec<f32>,
    gates: Vec<f32>,
    index_values: Vec<f32>,
    index_gates: Vec<f32>,
    /// The rows that the batch completed, and their index keys.
    rows: Vec<f32>,
    keys: Vec<f32>,
    /// Where each of them belongs: a part of the batch, and its number.
    done: Vec<(usize, usize)>,
    /// The rows that later choices are limited to.
    candidates: Selection,
    groups: HeadBuffers,
    out: Vec<f32>,
}

impl Pass<'_, '_> {
    /// A layer of DeepSeek V4's attention. Reads the normalized inputs in
    /// `h` and leaves the block's output for the active rows at the start of
    /// `h`.
    pub(super) fn compressed_attention(
        &mut self,
        run: &LayerRun,
        w: &CompressWeights,
        h: &mut [f32],
        a: &mut AttentionScratch,
        s: &mut CompressScratch,
    ) {
        let (config, rope, spec) = (self.config, self.rope, run.spec);
        let shape = config.compress.expect("these layers have their settings");
        let kernels = self.engine.kernels;
        let (d, eps) = (config.n_embd, config.norm_eps);
        let (count, n_active) = (self.count, run.active.len());
        let (n_head, width, q_rank) = (spec.n_head, spec.head_dim, w.q_a.rows);
        // The start of a row, or of a query head, is not rotated.
        let still = width - spec.rope_dims;

        // The row of every token, and what it has for rows of blocks. The
        // queries of the active ones only.
        let kv = &mut a.k[..count * width];
        s.compressed.resize(n_active * q_rank, 0.0);
        let mut kept = vec![Target::new(&w.kv, &mut *kv)];
        let pooled_keys = match &w.index_rows {
            Some(IndexRows::Pooled(pool)) => Some(pool),
            _ => None,
        };
        for (pool, values, gates) in [
            (w.rows.as_ref(), &mut s.values, &mut s.gates),
            (pooled_keys, &mut s.index_values, &mut s.index_gates),
        ] {
            let Some(pool) = pool else { continue };
            for (map, out) in [(&pool.value, values), (&pool.gate, gates)] {
                let Some(map) = map else { continue };
                out.resize(count * map.rows, 0.0);
                kept.push(Target::new(map, out));
            }
        }
        let mut queried = vec![Target::new(&w.q_a, &mut s.compressed)];
        if let Some(queries) = &w.index {
            let rows = (count, n_active);
            a.index
                .add_targets((None, queries), rows, &mut kept, &mut queried);
        }
        self.project(h, run, kept, queried);
        self.lap(Phase::Project);

        for part in self.parts.iter_mut() {
            for token in part.rows.clone() {
                let row = &mut kv[token * width..(token + 1) * width];
                rms_norm_in_place(kernels, row, &w.kv_norm, eps);
                rotate(&mut row[still..], rope.row(run.index, token), config.rope);
                let position = part.position(token);
                part.context.kv.write(run.index, position, row, &[]);
            }
        }
        if let (Some(pool), Some(blocks)) = (&w.rows, &spec.block_rows) {
            self.block_rows(run, w, (pool, blocks), s);
        }
        self.lap(Phase::Rotate);
        if n_active == 0 {
            return;
        }

        for row in s.compressed.chunks_exact_mut(q_rank) {
            rms_norm_in_place(kernels, row, &w.q_a_norm, eps);
        }
        let q = &mut a.q[..n_active * n_head * width];
        let mut targets = vec![Target::new(&w.q, &mut *q)];
        if let Some(queries) = &w.index {
            a.index.add_compressed(queries, n_active, &mut targets);
        }
        self.multiply(&s.compressed, q_rank, &mut targets);
        self.lap(Phase::Project);
        for (row, token) in q.chunks_exact_mut(n_head * width).zip(run.active.clone()) {
            let angles = rope.row(run.index, token);
            for head in row.chunks_exact_mut(width) {
                if shape.query_norm {
                    rms_norm_unit(kernels, head, eps);
                }
                rotate(&mut head[still..], angles, config.rope);
            }
        }
        self.lap(Phase::Rotate);

        // What every token attends to: the window, and the rows of the
        // blocks that are over, or those that were chosen of them. The choice
        // may be that of an earlier layer.
        if let Some(queries) = &w.index {
            self.choose_rows(run, queries, h, (&mut a.index, &mut s.candidates), &a.slots);
        }
        let mut sources = [(run.index, Seen::Window(spec.window)); 2];
        let mut used = 1;
        if let Some(blocks) = &spec.block_rows {
            let seen = match a.index.selection_of(spec) {
                Some(chosen) => Seen::Chosen(chosen),
                None => Seen::All(blocks.ratio),
            };
            sources[1] = (blocks.slot, seen);
            used = 2;
        }
        let query = SharedQuery {
            q,
            first_row: run.active.start,
            n_head,
            width,
            scale: spec.attention_scale,
            sinks: Some(&w.sinks),
            sources: &sources[..used],
        };
        let attended = &mut a.attended[..n_active * n_head * width];
        attend_rows(
            &self.engine,
            self.parts,
            &query,
            &a.slots,
            &mut a.partials,
            attended,
        );
        let rows = attended.chunks_exact_mut(n_head * width);
        for (row, token) in rows.zip(run.active.clone()) {
            let angles = rope.row(run.index, token);
            for head in row.chunks_exact_mut(width) {
                rotate_back(&mut head[still..], angles, config.rope);
            }
        }
        self.lap(Phase::Attention);

        // Each group of heads is narrowed by a map of its own, and one map
        // takes them all to the hidden state.
        let (groups, rank) = (shape.groups, shape.output_rank);
        let group = n_head / groups * width;
        s.groups.inputs.resize(n_active * n_head * width, 0.0);
        s.groups.outputs.resize(n_active * groups * rank, 0.0);
        for (token, row) in attended.chunks_exact(groups * group).enumerate() {
            for (index, part) in row.chunks_exact(group).enumerate() {
                let place = (index * n_active + token) * group;
                s.groups.inputs[place..place + group].copy_from_slice(part);
            }
        }
        let narrow = per_head_multiply(self, &w.out_a, groups, n_active, group, &mut s.groups);
        s.out.resize(n_active * groups * rank, 0.0);
        gather_by_token(narrow, &mut s.out, groups, n_active, rank, rank, 0);
        let out = &mut h[..n_active * d];
        self.multiply(&s.out, groups * rank, &mut [Target::new(&w.out_b, out)]);
        self.lap(Phase::AttentionOut);
    }

    /// Adds every token of the batch to its block, and stores the rows of
    /// the blocks that are over with them, and their index keys.
    fn block_rows(
        &mut self,
        run: &LayerRun,
        w: &CompressWeights,
        (pool, shape): (&PoolWeights, &BlockRows),
        s: &mut CompressScratch,
    ) {
        let (config, rope, spec) = (self.config, self.rope, run.spec);
        let (kernels, eps) = (self.engine.kernels, config.norm_eps);
        let blocks = |pool| Blocks::of(pool, shape.ratio, shape.overlap);
        let rows = blocks(pool);
        let index = match &w.index_rows {
            Some(IndexRows::Pooled(pool)) => Some(blocks(pool)),
            _ => None,
        };
        let inputs = rows.inputs();
        let gates = pool.gate.as_ref().map_or(0, |_| inputs);
        s.rows.clear();
        s.keys.clear();
        s.done.clear();
        for (number, part) in self.parts.iter_mut().enumerate() {
            for token in part.rows.clone() {
                let position = part.position(token);
                let state = part.context.recurrent.block(run.index).state;
                let split = state.len().min(POOL_FLOATS * inputs);
                let (row_state, index_state) = state.split_at_mut(split);
                let of = |size: usize| token * size..(token + 1) * size;
                let own = (&s.values[of(inputs)], &mut s.gates[of(gates)]);
                let done = rows.add(kernels, eps, position, own, row_state, &mut s.rows);
                if let Some(index) = &index {
                    let size = index.inputs();
                    let own = (&s.index_values[of(size)], &mut s.index_gates[of(size)]);
                    index.add(kernels, eps, position, own, index_state, &mut s.keys);
                }
                s.done.extend(done.map(|block| (number, block)));
            }
        }
        if s.done.is_empty() {
            return;
        }
        // Keys that are made of the rows, before these are rotated.
        let width = spec.head_dim;
        if let Some(IndexRows::Mapped { map, norm }) = &w.index_rows {
            s.keys.resize(s.done.len() * map.rows, 0.0);
            self.multiply(&s.rows, width, &mut [Target::new(map, &mut s.keys)]);
            for key in s.keys.chunks_exact_mut(map.rows) {
                rms_norm_in_place(kernels, key, norm, eps);
            }
        }
        // Both are rotated as the first position of the block is.
        for (at, &(number, block)) in s.done.iter().enumerate() {
            let angles = rope.at(run.index, block * shape.ratio);
            let kv = &mut self.parts[number].context.kv;
            let mut store = |slot: usize, row: &mut [f32]| {
                let still = row.len() - spec.rope_dims;
                rotate(&mut row[still..], &angles, config.rope);
                kv.write(slot, block, row, &[]);
            };
            store(shape.slot, &mut s.rows[at * width..(at + 1) * width]);
            if let (Some(_), Some(index)) = (&w.index_rows, &spec.index) {
                let width = s.keys.len() / s.done.len();
                store(index.slot, &mut s.keys[at * width..(at + 1) * width]);
            }
        }
    }

    /// Chooses the rows of blocks that the active tokens attend to, by the
    /// layer's own indexer, whose queries were computed. `h` holds the
    /// normalized inputs of the block. `candidates` is what limits the later
    /// choices once a layer has named it.
    fn choose_rows(
        &mut self,
        run: &LayerRun,
        w: &IndexerQueries,
        h: &[f32],
        (s, candidates): (&mut IndexerScratch, &mut Selection),
        slots: &Slots,
    ) {
        let own = run.spec.own_index(run.index);
        let own = own.expect("a layer with an indexer has its settings");
        self.index_queries(run, w, h, s);
        let parts = &*self.parts;
        let visible = |row: usize| blocks_over(parts, row, own.ratio);
        let limits = self.config.compress.and_then(|shape| shape.candidates);
        let choice = Choice {
            engine: &self.engine,
            parts,
            shape: s.shape.expect("these layers always choose"),
            slot: own.slot,
            span: 1,
            visible: &visible,
            within: None,
            first_row: run.active.start,
            queries: &s.queries,
            weights: &s.weights,
            slots,
        };
        let within = limits.filter(|limits| limits.source < run.index);
        let limited = Choice {
            within: within.map(|_| &*candidates),
            ..choice
        };
        limited.run(run.active.len(), &mut s.scores, &mut s.selection);
        if let Some(limits) = limits.filter(|limits| limits.source == run.index) {
            // The stretches of rows that hold the best ones. The last is
            // always among them, since it may have only just begun.
            let stretches = Choice {
                shape: Indexer {
                    block: limits.size,
                    top: limits.most,
                    local: 1,
                    ..choice.shape
                },
                ..choice
            };
            stretches.run(run.active.len(), &mut s.scores, candidates);
        }
        self.lap(Phase::Attention);
    }
}

/// How many blocks of `ratio` positions are over with row `row` of the
/// batch.
fn blocks_over(parts: &[Part<'_>], row: usize, ratio: usize) -> usize {
    (part_of(parts, row).position(row) + 1) / ratio
}
