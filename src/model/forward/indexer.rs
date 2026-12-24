//! Sparse attention: an indexer that chooses what a token attends to.
//!
//! A long context is mostly irrelevant to any one token. So a small part of a
//! block, its indexer, scores what is visible for the token, and the
//! attention only sees the best of it. An indexer has a few queries per token
//! and one short key per position, which the cache keeps beside those of the
//! attention.
//!
//! In DeepSeek's sparse attention (DeepSeek V3.2, GLM 5, dots.note, Mistral
//! Large 4, Hy 4) the heads choose together, for all heads of the attention:
//!
//! ```text
//! q_i    = rotate(c_q * Wq_i)            from the compressed query
//! k      = rotate(norm(h * Wk))
//! score  = sum over heads i of w_i * max(0, q_i . k)      w = h * Ww
//! ```
//!
//! A key may also stand for a block of positions, which it is pooled of
//! (`forward/pool.rs`). In Hy 4 Flash and GLM 5 Next it chooses these
//! positions. In DeepSeek V4 it chooses the row that stands for the same
//! block, and the keys are made and kept where the rows are
//! (`forward/compress.rs`).
//!
//! In Qwen 4 Exp nothing weighs the heads, and the key of a block is the mean
//! of its positions' keys:
//!
//! ```text
//! q_i    = rotate(norm(h * Wq_i))
//! k      = rotate(norm(mean over the block of h * Wk))
//! score  = sum over heads i of max(0, q_i . k)
//! ```
//!
//! MiniMax M3 chooses blocks of positions that have a key each, and each head
//! of the indexer does so for one key/value head of the attention. A block
//! counts as much as the best key in it, and the last few blocks are always
//! in:
//!
//! ```text
//! q_i    = rotate(norm(h * Wq_i))
//! k      = rotate(norm(h * Wk))
//! score  = max over positions of the block of q_i . k
//! ```
//!
//! What is chosen is a [`Selection`], ranges of rows for every token of the
//! batch, which `attend` and `attend_rows` read in place of all that is
//! visible. A layer without an indexer of its own may take the choice of an
//! earlier one.
//!
//! A context that never gets longer than what is always chosen needs none of
//! this. Then the keys are neither computed nor kept (see
//! [`Config::indexer_for`](crate::model::config::Config::indexer_for)).

use std::ops::Range;

use super::pool::Blocks;
use super::{
    INLINE_ATTENTION_WORK, LayerRun, Part, Pass, Phase, SharedOutput, Slots, part_of,
    rms_norm_in_place, rotate,
};
use crate::model::blocks::{IndexerKeys, IndexerQueries, IndexerWeights, PoolWeights, QueryInput};
use crate::model::config::{Indexer, LayerSpec};
use crate::model::matmul::{Engine, Target};
use crate::model::rwkv::layer_norm;

/// Scores held at a time, unless those of one row are more.
const SCORES: usize = 1 << 20;

/// Keys a thread scores at once, at least.
const PIECE: usize = 256;

/// Buffers of the indexers. Empty for models without one, and for contexts
/// that need none.
#[derive(Default)]
pub(super) struct IndexerScratch {
    /// The shape of the indexers, when they are in use.
    pub shape: Option<Indexer>,
    /// Each token's key, and what becomes part of a block's where one key
    /// stands for several positions.
    keys: Vec<f32>,
    values: Vec<f32>,
    gates: Vec<f32>,
    /// What the queries are made from, where that has a norm of its own.
    inputs: Vec<f32>,
    /// Each active token's queries, and how much each of them counts.
    pub queries: Vec<f32>,
    pub weights: Vec<f32>,
    /// The scores of some active tokens' blocks.
    pub scores: Vec<f32>,
    /// What was chosen last.
    pub selection: Selection,
}

/// The rows of a cache slot that each row of a batch attends to.
#[derive(Default)]
pub(super) struct Selection {
    /// The row of the batch that the first lists are of.
    first_row: usize,
    /// Lists per row: one, or one per key/value head.
    per_row: usize,
    /// Ranges in order, which do not touch.
    lists: Vec<Vec<Range<u32>>>,
    /// How many rows the longest list holds.
    most: usize,
}

impl Selection {
    /// What row `row` of the batch attends to, in key/value head `head`.
    pub fn of(&self, row: usize, head: usize) -> &[Range<u32>] {
        &self.lists[(row - self.first_row) * self.per_row + head.min(self.per_row - 1)]
    }

    /// How many rows a row of the batch attends to at most.
    pub fn most(&self) -> usize {
        self.most
    }
}

/// How many rows the ranges hold.
pub(super) fn held(ranges: &[Range<u32>]) -> usize {
    ranges.iter().map(Range::len).sum()
}

/// Adds rows to a list, which come after those that it holds.
fn push(list: &mut Vec<Range<u32>>, rows: Range<usize>) {
    let (start, end) = (rows.start as u32, rows.end as u32);
    match list.last_mut() {
        _ if start == end => {}
        // Rows that follow the last ones directly are one range with them.
        Some(range) if range.end == start => range.end = end,
        _ => list.push(start..end),
    }
}

/// The lists of a selection while threads fill them, each its own.
struct SharedLists(*mut Vec<Range<u32>>);

// SAFETY: every unit of work writes a list of its own.
unsafe impl Sync for SharedLists {}

impl SharedLists {
    /// List `index`.
    ///
    /// # Safety
    ///
    /// The list must exist, and no other thread may use it at the same time.
    #[allow(clippy::mut_from_ref)]
    unsafe fn list(&self, index: usize) -> &mut Vec<Range<u32>> {
        // SAFETY: guaranteed by the caller.
        unsafe { &mut *self.0.add(index) }
    }
}

/// The first `len` floats of a buffer, which grows to hold them.
fn room(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

impl IndexerScratch {
    /// Buffers for indexers of this shape, if they are in use.
    pub fn new(shape: Option<Indexer>) -> IndexerScratch {
        IndexerScratch {
            shape,
            ..IndexerScratch::default()
        }
    }

    /// A layer's indexer, if it is in use.
    pub fn of<'w>(&self, weights: &'w Option<Box<IndexerWeights>>) -> Option<&'w IndexerWeights> {
        weights.as_deref().filter(|_| self.shape.is_some())
    }

    /// What a layer attends to whose rows are chosen. `None` for one that
    /// sees all that is visible.
    pub fn selection_of(&self, spec: &LayerSpec) -> Option<&Selection> {
        spec.index.and(self.shape).map(|_| &self.selection)
    }

    /// Adds what an indexer makes of the hidden state to the maps of a block:
    /// the keys of all `count` rows, where it makes them of that, and for the
    /// `active` ones how much each head counts. The queries too, when they
    /// read the hidden state as it is.
    pub fn add_targets<'t>(
        &'t mut self,
        (keys, queries): (Option<&'t IndexerKeys>, &'t IndexerQueries),
        (count, active): (usize, usize),
        kept: &mut Vec<Target<'t>>,
        queried: &mut Vec<Target<'t>>,
    ) {
        if let Some(keys) = keys {
            let out = room(&mut self.keys, count * keys.k.rows);
            kept.push(Target::new(&keys.k, out));
            if let Some(PoolWeights {
                value: None,
                gate: Some(gate),
                ..
            }) = &keys.pool
            {
                let out = room(&mut self.gates, count * gate.rows);
                kept.push(Target::new(gate, out));
            }
        }
        if let Some(weights) = &queries.weights {
            let out = room(&mut self.weights, active * weights.rows);
            queried.push(Target::new(weights, out));
        }
        if let QueryInput::Hidden = queries.input {
            let out = room(&mut self.queries, active * queries.q.rows);
            queried.push(Target::new(&queries.q, out));
        }
    }

    /// Adds the queries of `active` rows to the maps of the compressed ones,
    /// for an indexer that makes them from these.
    pub fn add_compressed<'t>(
        &'t mut self,
        queries: &'t IndexerQueries,
        active: usize,
        targets: &mut Vec<Target<'t>>,
    ) {
        if let QueryInput::Compressed = queries.input {
            let out = room(&mut self.queries, active * queries.q.rows);
            targets.push(Target::new(&queries.q, out));
        }
    }
}

impl Pass<'_, '_> {
    /// The indexer of a layer. Keeps the keys of every row, and chooses what
    /// the active ones attend to. `h` holds the block's normalized inputs.
    pub(super) fn select(
        &mut self,
        run: &LayerRun,
        w: &IndexerWeights,
        h: &[f32],
        s: &mut IndexerScratch,
        slots: &Slots,
    ) {
        let own = run.spec.own_index(run.index);
        let own = own.expect("a layer with an indexer has its settings");
        self.lap(Phase::Rotate);
        self.index_keys(run, &w.keys, s);
        if run.active.is_empty() {
            return;
        }
        self.index_queries(run, &w.queries, h, s);

        // A key that stands for a block is seen once the block is over.
        let parts = &*self.parts;
        let shape = s.shape.expect("only an indexer in use selects");
        let visible = |row: usize| shape.seen(part_of(parts, row).position(row), own.ratio);
        let choice = Choice {
            engine: &self.engine,
            parts,
            shape,
            slot: own.slot,
            span: own.ratio,
            visible: &visible,
            within: None,
            first_row: run.active.start,
            queries: &s.queries,
            weights: &s.weights,
            slots,
        };
        choice.run(run.active.len(), &mut s.scores, &mut s.selection);
        if shape.tail {
            let Selection { lists, most, .. } = &mut s.selection;
            for (row, list) in run.active.clone().zip(lists) {
                let after = part_of(parts, row).position(row) + 1;
                push(list, visible(row) * own.ratio..after);
                *most = held(list).max(*most);
            }
        }
        self.lap(Phase::Attention);
    }

    /// Keeps the keys of every token of the batch, which were computed, or
    /// those of the blocks that are over with them.
    fn index_keys(&mut self, run: &LayerRun, w: &IndexerKeys, s: &mut IndexerScratch) {
        let shape = s.shape.expect("only an indexer in use keeps keys");
        let own = run.spec.own_index(run.index);
        let own = own.expect("a layer with an indexer has its settings");
        let (config, rope, kernels) = (self.config, self.rope, self.engine.kernels);
        let (width, count, eps) = (shape.width, self.count, config.norm_eps);
        let rotary = shape.rotary(run.spec);
        let keys = &mut s.keys[..count * width];
        if let Some(norm) = &w.norm {
            for key in keys.chunks_exact_mut(width) {
                match shape.norm_eps {
                    Some(eps) => layer_norm(key, &norm.gain, &norm.bias, eps),
                    None => rms_norm_in_place(kernels, key, &norm.gain, eps),
                }
            }
        }
        let Some(pool) = &w.pool else {
            for part in self.parts.iter_mut() {
                for token in part.rows.clone() {
                    let key = &mut keys[token * width..(token + 1) * width];
                    let angles = rope.row(run.index, token);
                    rotate(&mut key[rotary.clone()], angles, shape.rope);
                    let position = part.position(token);
                    part.context.kv.write(own.slot, position, key, &[]);
                }
            }
            return;
        };
        // The gates of keys that are pooled as they are were computed.
        let gated = if pool.gate.is_some() { width } else { 0 };
        let gates = room(&mut s.gates, count * gated);
        let values = match (&pool.value, &pool.gate) {
            (Some(value), Some(gate)) => {
                let values = room(&mut s.values, count * width);
                let mut targets = [
                    Target::new(value, &mut *values),
                    Target::new(gate, &mut *gates),
                ];
                self.multiply(keys, width, &mut targets);
                &*values
            }
            _ => &*keys,
        };
        let blocks = Blocks::of(pool, own.ratio, false);
        let mut row = Vec::with_capacity(width);
        for part in self.parts.iter_mut() {
            for token in part.rows.clone() {
                let position = part.position(token);
                let of = |width: usize| token * width..(token + 1) * width;
                let inputs = (&values[of(width)], &mut gates[of(gated)]);
                let state = part.context.recurrent.block(run.index).state;
                row.clear();
                let done = blocks.add(kernels, eps, position, inputs, state, &mut row);
                let Some(block) = done else { continue };
                // A block's key is rotated as its first position is. With
                // M-RoPE that is the place's four numbers, which differ
                // from its index after an image (Hy 4 Flash): Tencent's
                // code keeps each group's first angles.
                let first = block * own.ratio;
                let angles = match self.config.rope_sections {
                    Some(_) => rope.at_axes(run.index, part.context.axes_of(first)),
                    None => rope.at(run.index, first),
                };
                rotate(&mut row[rotary.clone()], &angles, shape.rope);
                part.context.kv.write(own.slot, block, &row, &[]);
            }
        }
    }

    /// Prepares the queries of the active rows, which were computed unless
    /// they read what has a norm of its own. `h` holds the block's normalized
    /// inputs.
    pub(super) fn index_queries(
        &mut self,
        run: &LayerRun,
        w: &IndexerQueries,
        h: &[f32],
        s: &mut IndexerScratch,
    ) {
        let shape = s.shape.expect("only an indexer in use has queries");
        let (config, rope, kernels) = (self.config, self.rope, self.engine.kernels);
        let (d, eps, width) = (config.n_embd, config.norm_eps, shape.width);
        let queries = room(&mut s.queries, run.active.len() * w.q.rows);
        if let QueryInput::Normalized(norm) = &w.input {
            let inputs = room(&mut s.inputs, run.active.len() * d);
            inputs.copy_from_slice(&h[run.active.start * d..run.active.end * d]);
            for row in inputs.chunks_exact_mut(d) {
                layer_norm(row, &norm.gain, &norm.bias, shape.norm_eps.unwrap_or(eps));
            }
            self.multiply(inputs, d, &mut [Target::new(&w.q, &mut *queries)]);
        }
        let rotary = shape.rotary(run.spec);
        let rows = queries.chunks_exact_mut(shape.heads * width);
        for (row, token) in rows.zip(run.active.clone()) {
            let angles = rope.row(run.index, token);
            for head in row.chunks_exact_mut(width) {
                if let Some(gain) = &w.norm {
                    rms_norm_in_place(kernels, head, gain, eps);
                }
                rotate(&mut head[rotary.clone()], angles, shape.rope);
            }
            if let Some(growth) = &w.growth {
                let position = part_of(self.parts, token).position(token);
                for (head, factor) in row.chunks_exact_mut(width).zip(growth.at(position)) {
                    head.iter_mut().for_each(|value| *value *= factor);
                }
            }
        }
    }
}

/// The choice of one layer's indexer for a batch. Every thread shares it.
pub(super) struct Choice<'a, 'p> {
    pub engine: &'a Engine<'a>,
    pub parts: &'a [Part<'p>],
    pub shape: Indexer,
    /// The cache slot that has the keys.
    pub slot: usize,
    /// Rows of the attention's cache slot that a key stands for.
    pub span: usize,
    /// How many of the keys a row of the batch sees. They are the first ones.
    pub visible: &'a (dyn Fn(usize) -> usize + Sync),
    /// What the choice is limited to, where an earlier one limits it. Only
    /// for blocks of one key.
    pub within: Option<&'a Selection>,
    /// The row of the batch that the first queries are of.
    pub first_row: usize,
    /// The queries of each row, and how much each of them counts.
    pub queries: &'a [f32],
    pub weights: &'a [f32],
    pub slots: &'a Slots,
}

/// A row whose blocks are scored.
struct Scored {
    row: usize,
    /// Keys it sees, and the blocks they make.
    visible: usize,
    blocks: usize,
    /// Where its scores start.
    scores: usize,
}

impl Choice<'_, '_> {
    /// Chooses for `n_active` rows, and leaves what it chose in `chosen`.
    pub fn run(&self, n_active: usize, scores: &mut Vec<f32>, chosen: &mut Selection) {
        let per_row = match self.shape.per_head {
            true => self.shape.heads,
            false => 1,
        };
        (chosen.first_row, chosen.per_row) = (self.first_row, per_row);
        let count = n_active * per_row;
        if chosen.lists.len() < count {
            chosen.lists.resize_with(count, Vec::new);
        }
        let lists = &mut chosen.lists[..count];
        let mut group = Vec::new();
        let mut total = 0;
        for row in 0..n_active {
            let token = self.first_row + row;
            let visible = (self.visible)(token);
            let blocks = visible.div_ceil(self.shape.block);
            let choices = match self.within {
                Some(within) => held(within.of(token, 0)),
                None => blocks,
            };
            if choices <= self.shape.top {
                // All of it, whatever the scores.
                let all = 0..visible as u32;
                let keys = match self.within {
                    Some(within) => within.of(token, 0),
                    None => std::slice::from_ref(&all),
                };
                for list in &mut lists[row * per_row..(row + 1) * per_row] {
                    list.clear();
                    for keys in keys {
                        let (start, end) = (keys.start as usize, keys.end as usize);
                        push(list, start * self.span..end * self.span);
                    }
                }
                continue;
            }
            if total > 0 && total + per_row * blocks > SCORES {
                self.choose(&group, per_row, total, scores, lists);
                group.clear();
                total = 0;
            }
            group.push(Scored {
                row,
                visible,
                blocks,
                scores: total,
            });
            total += per_row * blocks;
        }
        self.choose(&group, per_row, total, scores, lists);
        let held = lists.iter().map(|list| held(list));
        chosen.most = held.max().unwrap_or(0);
    }

    /// Scores the blocks of the rows of `group`, `total` scores, and chooses
    /// the best of each.
    fn choose(
        &self,
        group: &[Scored],
        per_row: usize,
        total: usize,
        scores: &mut Vec<f32>,
        lists: &mut [Vec<Range<u32>>],
    ) {
        if group.is_empty() {
            return;
        }
        let shape = &self.shape;
        scores.clear();
        scores.resize(total, 0.0);
        let shared = SharedOutput(scores.as_mut_ptr());
        // Every row's blocks, in pieces for the threads.
        let per_piece = PIECE.div_ceil(shape.block);
        let pieces: Vec<(&Scored, Range<usize>)> = group
            .iter()
            .flat_map(|scored| {
                let starts = (0..scored.blocks).step_by(per_piece);
                starts.map(move |start| (scored, start..(start + per_piece).min(scored.blocks)))
            })
            .collect();
        let score = |index: usize, slot: usize| {
            let (scored, blocks) = &pieces[index];
            self.score(scored, blocks, per_row, &shared, slot);
        };
        let keys = per_piece.saturating_mul(shape.block);
        let work = pieces.len() * shape.heads * shape.width;
        self.spread(pieces.len(), work.saturating_mul(keys), &score);

        let shared = SharedOutput(scores.as_mut_ptr());
        let lists = SharedLists(lists.as_mut_ptr());
        let choose = |index: usize, slot: usize| {
            let (scored, list) = (&group[index / per_row], index % per_row);
            let start = scored.scores + list * scored.blocks;
            // SAFETY: this unit is the only one with these scores and this
            // list, and the buffers hold those of every row.
            let (scores, list) = unsafe {
                (
                    shared.slice(start, scored.blocks),
                    lists.list(scored.row * per_row + list),
                )
            };
            // SAFETY: this thread is the only user of its slot.
            let (copy, _) = unsafe { &mut *self.slots.0[slot].get() };
            best(shape, scores, scored.visible, self.span, copy, list);
        };
        self.spread(group.len() * per_row, 8 * total, &choose);
    }

    /// Runs `units` units on the threads, or on this one when they are
    /// little `work`.
    fn spread(&self, units: usize, work: usize, unit: &(dyn Fn(usize, usize) + Sync)) {
        if work <= INLINE_ATTENTION_WORK {
            (0..units).for_each(|index| unit(index, 0));
        } else {
            self.engine.pool.run_slotted(units, unit);
        }
    }

    /// Scores `blocks` of one row, into the row's lists in `out`. Keys that
    /// are not to be chosen score negative infinity.
    fn score(
        &self,
        scored: &Scored,
        blocks: &Range<usize>,
        per_row: usize,
        out: &SharedOutput,
        slot: usize,
    ) {
        let (shape, kernels) = (&self.shape, self.engine.kernels);
        let (heads, width, block) = (shape.heads, shape.width, shape.block);
        let token = self.first_row + scored.row;
        let kv = &part_of(self.parts, token).context.kv;
        let queries = &self.queries[scored.row * heads * width..][..heads * width];
        // SAFETY: this unit is the only one with these blocks of the row, and
        // the lists of the row lie one after the other in the scores.
        let list = |list: usize| unsafe {
            let start = scored.scores + list * scored.blocks + blocks.start;
            out.slice(start, blocks.len())
        };
        (0..per_row).for_each(|index| list(index).fill(f32::NEG_INFINITY));
        // SAFETY: this thread is the only user of its slot.
        let (products, sums) = unsafe { &mut *self.slots.0[slot].get() };
        let (from, to) = (
            blocks.start * block,
            (blocks.end * block).min(scored.visible),
        );
        let all = 0..scored.visible as u32;
        let seen = match self.within {
            Some(within) => within.of(token, 0),
            None => std::slice::from_ref(&all),
        };
        for keys in seen {
            let (from, to) = (from.max(keys.start as usize), to.min(keys.end as usize));
            if from >= to {
                continue;
            }
            kv.for_each_run(self.slot, 0, from, to, |first, keys, _| {
                let n = keys.count(width);
                products.clear();
                products.resize(heads * n, 0.0);
                kernels.dot_rows_any(queries, keys, width, products, n);
                if shape.per_head {
                    for (head, scores) in products.chunks_exact(n).enumerate() {
                        raise(list(head), blocks.start, block, first, scores);
                    }
                    return;
                }
                sums.clear();
                sums.resize(n, 0.0);
                let weights = match shape.weighted {
                    true => &self.weights[scored.row * heads..][..heads],
                    false => &[],
                };
                for (head, scores) in products.chunks_exact(n).enumerate() {
                    let weight = weights.get(head).copied().unwrap_or(1.0);
                    for (sum, &score) in sums.iter_mut().zip(scores) {
                        *sum += weight * score.max(0.0);
                    }
                }
                raise(list(0), blocks.start, block, first, sums);
            });
        }
    }
}

/// Raises the scores of blocks of `block` keys to those of the keys from
/// `first` on, where they are better. `best` starts with block `start`.
fn raise(best: &mut [f32], start: usize, block: usize, first: usize, scores: &[f32]) {
    if block == 1 {
        return best[first - start..][..scores.len()].copy_from_slice(scores);
    }
    let (mut first, mut rest) = (first, scores);
    while !rest.is_empty() {
        let number = first / block;
        let count = ((number + 1) * block - first).min(rest.len());
        let (own, after) = rest.split_at(count);
        let best = &mut best[number - start];
        *best = own.iter().fold(*best, |best, &score| best.max(score));
        (first, rest) = (first + count, after);
    }
}

/// Chooses the best of the blocks with these `scores`, of which the last ends
/// at key `visible`, and puts the rows of their keys in `list`, `span` for
/// each. Of blocks that score the same, the earlier ones are in, where
/// llama.cpp keeps those that its heap happens to leave. With few queries
/// that is not rare: a key that none of them points to scores exactly zero.
/// `copy` is scratch.
fn best(
    shape: &Indexer,
    scores: &mut [f32],
    visible: usize,
    span: usize,
    copy: &mut Vec<f32>,
    list: &mut Vec<Range<u32>>,
) {
    let local = shape.local.min(scores.len());
    let last = scores.len() - local;
    scores[last..].fill(f32::INFINITY);
    copy.clear();
    copy.extend_from_slice(scores);
    let (_, &mut bar, _) = copy.select_nth_unstable_by(shape.top - 1, |a, b| b.total_cmp(a));
    // Everything above the bar is in, and what is left of the places goes to
    // those on it.
    let above = scores.iter().filter(|&&score| score > bar).count();
    let mut places = shape.top.saturating_sub(above);
    list.clear();
    for (index, &score) in scores.iter().enumerate() {
        let on = score == bar && places > 0;
        if on {
            places -= 1;
        }
        if (on || score > bar) && score > f32::NEG_INFINITY {
            let end = ((index + 1) * shape.block).min(visible);
            push(list, index * shape.block * span..end * span);
        }
    }
    // Scores that are not numbers choose nothing. A token attends to
    // something all the same.
    if list.is_empty() {
        push(list, 0..visible * span);
    }
}

#[cfg(test)]
// The lists are of ranges, and some have one.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;
    use crate::model::config::Rope;
    use crate::testing::Rng;

    /// An indexer that chooses `top` blocks, the `local` last ones among them.
    fn shape(block: usize, top: usize, local: usize) -> Indexer {
        Indexer {
            heads: 1,
            width: 2,
            rope: Rope::Halves,
            rotates_end: false,
            norm_eps: None,
            block,
            top,
            local,
            per_head: block > 1,
            weighted: block == 1,
            own: true,
            tail: false,
        }
    }

    /// The positions that are chosen of blocks with these scores. The last
    /// block has one visible position.
    fn chosen(scores: &[f32], block: usize, top: usize, local: usize) -> Vec<Range<u32>> {
        let mut list = vec![7..9];
        let visible = scores.len() * block - (block - 1);
        let shape = shape(block, top, local);
        let (mut scores, mut copy) = (scores.to_vec(), Vec::new());
        best(&shape, &mut scores, visible, 1, &mut copy, &mut list);
        list
    }

    #[test]
    fn the_best_positions_are_chosen_in_order() {
        let scores = [0.5, -1.0, 3.0, 2.0, 0.0, 2.5];
        assert_eq!(chosen(&scores, 1, 3, 0), [2..4, 5..6]);
        assert_eq!(chosen(&scores, 1, 1, 0), [2..3]);
        assert_eq!(chosen(&scores, 1, 6, 0), [0..6]);
        // The earlier of those that score the same.
        let scores = [0.0, 1.0, 0.0, -0.0, 0.0, 1.0];
        assert_eq!(chosen(&scores, 1, 4, 0), [0..3, 5..6]);
        // Those that are not to be chosen are left out.
        let none = f32::NEG_INFINITY;
        assert_eq!(chosen(&[1.0, none, 3.0], 1, 3, 0), [0..1, 2..3]);
        assert_eq!(chosen(&[none, 4.0, none, none], 1, 2, 0), [1..2]);
        let mut rng = Rng(9);
        for len in [10, 500] {
            let scores = rng.floats(len, -1.0, 1.0);
            let mut order: Vec<u32> = (0..len as u32).collect();
            order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
            for top in [1, 3, 9, 499] {
                let mut want = order[..top.min(len)].to_vec();
                want.sort();
                let got = chosen(&scores, 1, top.min(len), 0);
                assert_eq!(got.into_iter().flatten().collect::<Vec<u32>>(), want);
            }
        }
    }

    #[test]
    fn blocks_are_chosen_whole_and_the_last_ones_always() {
        // The last block has one visible position.
        let scores = [5.0, 1.0, 4.0, 2.0, 0.0];
        assert_eq!(chosen(&scores, 4, 2, 0), [0..4, 8..12]);
        assert_eq!(chosen(&scores, 4, 2, 1), [0..4, 16..17]);
        assert_eq!(chosen(&scores, 4, 3, 2), [0..4, 12..17]);
        // Of more last blocks than may be chosen, some are.
        assert_eq!(chosen(&scores, 4, 2, 9), [0..8]);
    }

    #[test]
    fn keys_may_stand_for_several_rows() {
        let (mut list, mut copy) = (Vec::new(), Vec::new());
        let mut scores = [0.5, 3.0, 2.0, 1.0];
        best(&shape(1, 2, 0), &mut scores, 4, 5, &mut copy, &mut list);
        assert_eq!(list, [5..15]);
    }

    #[test]
    fn broken_scores_choose_everything() {
        let scores = [f32::NAN; 5];
        assert_eq!(chosen(&scores, 1, 2, 0), [0..5]);
        // Numbers among them still rank.
        let scores = [f32::NAN, 1.0, 3.0, f32::NEG_INFINITY, 2.0];
        assert_eq!(chosen(&scores, 1, 2, 0), [2..3]);
    }

    #[test]
    fn a_block_scores_as_much_as_its_best_key() {
        let scores: Vec<f32> = [3, 1, 4, 1, 5, 9, 2, 6].map(|score| score as f32).to_vec();
        // Blocks of three, of which the scores of two keys are missing at
        // the start, and one at the end. They come in two runs.
        let mut best = [f32::NEG_INFINITY; 4];
        raise(&mut best, 1, 3, 5, &scores[..3]);
        raise(&mut best, 1, 3, 8, &scores[3..]);
        assert_eq!(best, [3.0, 4.0, 9.0, 6.0]);
        // Each key is a block of its own.
        let mut best = [0.0; 4];
        raise(&mut best, 2, 1, 3, &scores[..3]);
        assert_eq!(best, [0.0, 3.0, 1.0, 4.0]);
    }

    #[test]
    fn ranges_that_follow_each_other_are_one() {
        let mut list = Vec::new();
        for rows in [4..6, 6..7, 9..10, 10..10, 10..13] {
            push(&mut list, rows);
        }
        assert_eq!(list, [4..7, 9..13]);
        assert_eq!(held(&list), 7);
    }
}
