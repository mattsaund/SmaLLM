//! Attention over the keys and values of the cache.
//!
//! For one head: score every visible position by the dot product of the
//! query with that position's key, turn the scores into weights with a
//! softmax, and sum the positions' values with those weights.
//!
//! A token that is generated goes through the cache by itself
//! ([`token_by_token`]). A prompt's tokens go through it together, a block
//! of positions at a time ([`block_by_block`]).

use std::ops::Range;

use super::indexer::{Selection, held};
use super::rows::finish;
use super::{INLINE_ATTENTION_WORK, Part, Slots, part_of};
use crate::kernels::{GEMM_COLS, GEMM_ROWS, Kernels, softmax_power, tanh_approx};
use crate::model::config::LayerSpec;
use crate::model::distance::{Distances, take_slope};
use crate::model::kv::KvCache;
use crate::model::matmul::{Engine, SharedOutput, TILE_BATCH};

/// Which rows see which in a prompt that a model reads both ways, whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Sight<'a> {
    /// Each sees all of them.
    #[default]
    All,
    /// The first rows, so many, see each other only. The others see all.
    First(usize),
    /// The first rows, so many, see all. After them come groups, which see
    /// the first rows and themselves. They end at these places.
    Groups(usize, &'a [usize]),
}

/// The positions that a row attends to: a stretch of them, and for a few rows
/// a second one behind it, which is empty for all others.
type Stretches = [Range<usize>; 2];

impl Sight<'_> {
    /// Where the stretch of rows ends that the row at `position` of `total` is
    /// in and sees.
    pub(super) fn end(&self, position: usize, total: usize) -> usize {
        let [first, second] = self.of(position, total);
        match second.is_empty() {
            true => first.end,
            false => second.end,
        }
    }

    /// What the row at `position` sees of a prompt of `total` rows.
    fn of(&self, position: usize, total: usize) -> Stretches {
        match *self {
            Sight::First(count) if position < count => [0..count, 0..0],
            Sight::Groups(first, ends) if position >= first => {
                let group = ends.partition_point(|&end| end <= position);
                let end = ends.get(group).map_or(total, |&end| end);
                match group.checked_sub(1) {
                    Some(before) => [0..first, ends[before]..end],
                    None => [0..end, 0..0],
                }
            }
            _ => [0..total, 0..0],
        }
    }
}

/// The queries of one attention call.
pub(super) struct Query<'a> {
    /// One row per token, all heads side by side.
    pub q: &'a [f32],
    /// The row of the batch that the first one belongs to.
    pub first_row: usize,
    /// Tokens only attend to earlier ones. Otherwise they attend to all of
    /// the batch, which is the whole input (embedding models).
    pub causal: bool,
    /// How many positions a token may look back, itself included, or both
    /// ways. Zero for no limit.
    pub window: usize,
    /// A window is the part of the context that the position falls in.
    pub chunked: bool,
    /// Soft cap on the scores, `cap * tanh(score / cap)`. Zero for none.
    pub softcap: f32,
    /// Each query head's sink score, when the model has them.
    pub sinks: Option<&'a [f32]>,
    /// A bias on each score from the distance between the positions
    /// (Inkling).
    pub bias: Option<RelBias<'a>>,
    /// Each query head's slope, for a bias that grows with the distance
    /// (ALiBi). Empty for none.
    pub slopes: &'a [f32],
    /// What an indexer chose of the visible positions, for each key/value
    /// head. Has neither a bias nor a window beside it.
    pub selection: Option<&'a Selection>,
    /// What is added to each score for the distance (T5).
    pub distances: Option<&'a Distances>,
    /// The keys and values are those of what the encoder read (T5), or of a
    /// model that a draft model guesses for.
    pub encoded: bool,
    /// A window that is not causal reaches to the end of the context, and
    /// back as far as a causal one (DFlash).
    pub ahead: bool,
}

impl<'a> Query<'a> {
    /// Queries that attend to all that came before, with nothing that changes
    /// their scores.
    pub fn plain(q: &'a [f32], first_row: usize) -> Query<'a> {
        Query {
            q,
            first_row,
            causal: true,
            window: 0,
            chunked: false,
            softcap: 0.0,
            sinks: None,
            bias: None,
            slopes: &[],
            selection: None,
            distances: None,
            encoded: false,
            ahead: false,
        }
    }
}

/// Inkling's bias on each score from the distance between the positions.
/// A head's relative query dots with the table's row for the distance, and
/// distances past the table get none. The head's own sink score is taken
/// off every score, which makes it a sink next to the zero sink the query
/// adds. None of it is scaled: llama.cpp adds it to the mask, which joins
/// the scores after their scale.
pub(super) struct RelBias<'a> {
    /// Relative queries: one row per token, `len` floats per head, the
    /// heads side by side.
    pub queries: &'a [f32],
    /// Each token's sink score per head.
    pub sinks: &'a [f32],
    /// `len` weights per distance.
    pub table: &'a [f32],
    pub len: usize,
}

impl Query<'_> {
    /// The positions that row `row` of the batch attends to, which is one of
    /// `part`'s, and the cache that holds them.
    fn seen<'p>(&self, part: &'p Part<'_>, row: usize) -> (&'p KvCache, Stretches) {
        let position = part.position(row);
        // Of several texts a row sees its own, and windows are parts of that.
        let Range { start, end: total } = part.text_at(position);
        // Rows that attend to each other both ways see the rest of their part.
        let last = match part.together {
            true => total,
            false => position + 1,
        };
        let back = |count: usize| (position + 1).saturating_sub(count).max(start);
        let seen = match self.window {
            0 if self.causal => start..last,
            0 if !self.encoded && part.texts.is_empty() => {
                return (&part.context.kv, part.sight.of(position, total));
            }
            0 => start..total,
            window if self.chunked => start + (position - start) / window * window..last,
            window if self.causal => back(window)..last,
            window if self.ahead => back(window)..total,
            // Half the window on each side.
            window => back(window / 2 + 1)..(position + window / 2 + 1).min(total),
        };
        // Or all that the encoder read, or what of it is in the window.
        match &part.context.encoded {
            Some(encoded) if self.encoded => (&encoded.kv, [seen.start..encoded.kv.len(), 0..0]),
            _ => (&part.context.kv, [seen, 0..0]),
        }
    }

    /// What the model does to a head's scores before the softmax. They are
    /// those of token `token` of the queries, a row of `part`, for the
    /// positions from `first` on.
    fn adjust(
        &self,
        part: &Part<'_>,
        spec: &LayerSpec,
        (token, head): (usize, usize),
        first: usize,
        scores: &mut [f32],
    ) {
        let position = part.position(self.first_row + token);
        if let Some(bias) = &self.bias {
            let len = bias.len;
            let extent = bias.table.len() / len;
            let at = token * spec.n_head + head;
            let relative = &bias.queries[at * len..(at + 1) * len];
            let sink = bias.sinks[at];
            for (index, score) in scores.iter_mut().enumerate() {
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
        if let Some(distances) = self.distances {
            distances.add(head, position, first, scores);
        }
        if self.softcap > 0.0 {
            let cap = self.softcap;
            scores
                .iter_mut()
                .for_each(|score| *score = cap * tanh_approx(*score / cap));
        }
        if let Some(&slope) = self.slopes.get(head) {
            take_slope(scores, first, position, slope);
        }
        if let Some(lean) = &part.context.lean {
            lean.add(first, scores);
        }
    }
}

/// Computes attention for every token and head of `query`, reading the
/// keys and values of cache layer `layer`.
pub(super) fn attend(
    engine: &Engine<'_>,
    parts: &[Part<'_>],
    layer: usize,
    spec: &LayerSpec,
    query: &Query<'_>,
    slots: &Slots,
    out: &mut [f32],
) {
    let tokens = query.q.len() / spec.q_dim();
    // As many tokens as the multiplies take tiles for, so that the tokens of
    // steps get the same results in any company. What an indexer chose for
    // each token are stretches of its own.
    if engine.tiles && tokens >= TILE_BATCH && query.selection.is_none() {
        block_by_block(engine, parts, layer, spec, query, slots, out);
    } else {
        token_by_token(engine, parts, layer, spec, query, slots, out);
    }
}

/// Attention for each token by itself.
///
/// The unit of work is one token and one key/value head. Query heads that
/// share that head are handled together, so its keys and values are read
/// from memory once instead of once per query head. Where that leaves
/// threads without work, as one token does in a model with one key/value
/// head, the query heads are split between them.
fn token_by_token(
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
    let (value_dim, out_dim) = (spec.value_width(), spec.out_dim());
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
        let (kv, all) = query.seen(part, row);
        let all = all.map(|some| some.start as u32..some.end as u32);
        let seen = match query.selection {
            Some(selection) => selection.of(row, kv_head),
            None => &all[..1 + usize::from(!all[1].is_empty())],
        };
        let visible = held(seen);
        // Each head's scores, with room for its sink at the end.
        let stride = visible + usize::from(query.sinks.is_some());
        // The query heads that read one key/value head sit side by side.
        let first_head = kv_head * shared + heads.start;
        let group = token * q_dim + first_head * head_dim;

        // SAFETY: this thread is the only user of its slot, and this unit
        // the only writer of its slice of the output.
        let (scores, scaled) = unsafe { &mut *slots.0[slot].get() };
        let place = token * out_dim + first_head * value_dim;
        let out = unsafe { output.slice(place, heads.len() * value_dim) };

        // Scaling the queries once is cheaper than scaling every score.
        scaled.clear();
        scaled.extend(
            query.q[group..group + group_dim]
                .iter()
                .map(|value| value * spec.attention_scale),
        );
        scores.clear();
        scores.resize(heads.len() * stride, 0.0);

        kv.for_each_seen(layer, kv_head, seen, |at, keys, _| {
            kernels.dot_rows_any(scaled, keys, head_dim, &mut scores[at..], stride);
        });
        for (head, head_scores) in scores.chunks_exact_mut(stride).enumerate() {
            let head = first_head + head;
            let mut scores = &mut head_scores[..visible];
            for some in seen {
                let (own, others) = scores.split_at_mut(some.len());
                query.adjust(part, spec, (token, head), some.start as usize, own);
                scores = others;
            }
            // A sink joins the softmax as one more score. Its weight is
            // never used, so the others add up to less than one.
            if let Some(sinks) = query.sinks {
                head_scores[visible] = sinks[head];
            }
            kernels.softmax(head_scores);
        }
        out.fill(0.0);
        let mut turned = false;
        kv.for_each_seen(layer, kv_head, seen, |at, _, values| {
            kernels.mix_rows_any(&scores[at..], values, value_dim, out, stride);
            turned |= values.rotated();
        });
        if turned {
            kernels.rotate(out, value_dim);
        }
    };

    // A unit reads about two floats per visible position and head element.
    let longest = parts.iter().map(|part| match &part.context.encoded {
        Some(encoded) if query.encoded => encoded.kv.len(),
        _ => part.first_position + part.rows.len(),
    });
    let visible = longest.max().unwrap_or(0);
    let visible = match (query.window, query.selection) {
        (0, None) => visible,
        (0, Some(selection)) => visible.min(selection.most()),
        (window, _) => visible.min(window),
    };
    let work_per_unit = 2 * visible * per_piece * head_dim;
    if units * work_per_unit <= INLINE_ATTENTION_WORK {
        (0..units).for_each(|index| unit(index, 0));
    } else {
        engine.pool.run_slotted(units, &unit);
    }
}

/// Positions whose keys and values are unpacked at a time.
const BLOCK: usize = 64;

/// The queries that go through a block together, at least where there are
/// enough, and at most.
const FEW_QUERIES: usize = 12;
const MANY_QUERIES: usize = 48;

/// Attention for the tokens of a prompt, many at a time.
///
/// Token by token, every token reads all of the keys and values from
/// memory. Here some tokens go through the cache together, [`BLOCK`]
/// positions at a time. Keys and values of a block are unpacked once for all
/// of them, and a matrix multiply computes sixteen scores of six queries at
/// a time, and sixteen elements of six sums. The softmax is taken block by
/// block: a query keeps its highest score so far and its sums so far, which
/// shrink when a higher score comes. So a thread needs room for one block,
/// however long the context is.
///
/// The unit of work is some tokens and one key/value head. The blocks are
/// counted from the beginning of a token's text, so a token's result does not
/// depend on those it goes with.
fn block_by_block(
    engine: &Engine<'_>,
    parts: &[Part<'_>],
    layer: usize,
    spec: &LayerSpec,
    query: &Query<'_>,
    slots: &Slots,
    out: &mut [f32],
) {
    let (tokens, n_kv) = (query.q.len() / spec.q_dim(), spec.n_head_kv);
    let shared = spec.n_head / n_kv;
    // Three units for each thread, so that none waits long for the last.
    let groups = (3 * engine.pool.threads()).div_ceil(n_kv);
    let few = FEW_QUERIES.div_ceil(shared);
    let many = (MANY_QUERIES / shared).max(few);
    let at_once = tokens.div_ceil(groups).clamp(few, many);
    let groups = tokens.div_ceil(at_once);
    let output = SharedOutput(out.as_mut_ptr());
    // The units that read the same keys and values follow each other, so
    // that threads find what others brought near.
    engine.pool.run_slotted(groups * n_kv, &|unit, slot| {
        let (kv_head, group) = (unit / groups, unit % groups);
        // SAFETY: this thread is the only user of its slot.
        let (floats, _) = unsafe { &mut *slots.0[slot].get() };
        let end = (group + 1) * tokens / groups;
        let mut first = group * tokens / groups;
        while first < end {
            // The tokens of one conversation at a time, or of one text.
            let row = query.first_row + first;
            let part = part_of(parts, row);
            let text = part.text_at(part.position(row));
            let last = part.rows.start + text.end - part.first_position;
            let own = first..last.saturating_sub(query.first_row).clamp(first + 1, end);
            first = own.end;
            through_blocks(
                engine.kernels,
                part,
                (layer, kv_head),
                spec,
                query,
                own,
                floats,
                &output,
            );
        }
    });
}

/// Takes the queries of `tokens`, which are all of one text of `part`, through the
/// keys and values of one head, and writes what they give.
#[allow(clippy::too_many_arguments)]
fn through_blocks(
    kernels: &Kernels,
    part: &Part<'_>,
    (layer, kv_head): (usize, usize),
    spec: &LayerSpec,
    query: &Query<'_>,
    tokens: Range<usize>,
    floats: &mut Vec<f32>,
    output: &SharedOutput,
) {
    let (head_dim, value_dim) = (spec.head_dim, spec.value_width());
    let shared = spec.n_head / spec.n_head_kv;
    let count = tokens.len() * shared;
    // The scaled queries, their scores of a block, their sums so far, and
    // for each its highest score and the sum of its weights. Then a block's
    // values or sixteen keys, and those keys turned.
    let sizes = [
        count * head_dim,
        count * BLOCK,
        count * value_dim,
        count * 2,
        (BLOCK * value_dim + GEMM_COLS).max(GEMM_COLS * head_dim),
        GEMM_COLS * head_dim,
    ];
    let total = sizes.iter().sum();
    if floats.len() < total {
        floats.resize(total, 0.0);
    }
    let mut rest = &mut floats[..total];
    let [queries, scores, sums, stats, unpacked, panel] = sizes.map(|size| {
        let (part, others) = std::mem::take(&mut rest).split_at_mut(size);
        rest = others;
        part
    });
    let heads = kv_head * shared..(kv_head + 1) * shared;
    for (queries, token) in queries
        .chunks_exact_mut(shared * head_dim)
        .zip(tokens.clone())
    {
        let from = &query.q[token * spec.q_dim() + heads.start * head_dim..];
        for (scaled, value) in queries.iter_mut().zip(from) {
            *scaled = value * spec.attention_scale;
        }
    }
    sums.fill(0.0);
    for stats in stats.chunks_exact_mut(2) {
        stats.copy_from_slice(&[f32::NEG_INFINITY, 0.0]);
    }

    let seen = |token: usize| query.seen(part, query.first_row + token);
    let kv = seen(tokens.start).0;
    // From the first position that any of them sees to the last.
    let (mut first, mut to) = (usize::MAX, 0);
    for token in tokens.clone() {
        for some in seen(token).1.iter().filter(|some| !some.is_empty()) {
            (first, to) = (first.min(some.start), to.max(some.end));
        }
    }
    debug_assert!(first < to, "a token sees itself at least");
    let (mut turned, mut sums_turned) = (false, false);
    let begins = part
        .text_at(part.position(query.first_row + tokens.start))
        .start;
    while first < to {
        let end = (begins + ((first - begins) / BLOCK + 1) * BLOCK).min(to);
        let n = end - first;
        // Between a prompt's first rows and a group there are others.
        let here = |some: &Range<usize>| some.start.max(first) < some.end.min(end);
        if !tokens
            .clone()
            .rev()
            .any(|token| seen(token).1.iter().any(here))
        {
            first = end;
            continue;
        }
        // A block of a text that does not begin where a chunk of the cache does may
        // be in two of them.
        scores.fill(0.0);
        for at in (0..n).step_by(GEMM_COLS) {
            // What an earlier block left behind the last keys gives scores that
            // are not used.
            let some = first + at..(first + at + GEMM_COLS).min(end);
            kv.for_each_run(layer, kv_head, some.start, some.end, |position, keys, _| {
                if keys.rotated() && !turned {
                    kernels.rotate(queries, head_dim);
                    turned = true;
                }
                let place = (position - some.start) * head_dim;
                kernels.widen_rows(keys, head_dim, &mut unpacked[place..]);
            });
            kernels.to_panel(unpacked, head_dim, panel);
            for group in (0..count).step_by(GEMM_ROWS) {
                let rows = GEMM_ROWS.min(count - group);
                let queries = &queries[group * head_dim..];
                let scores = &mut scores[group * BLOCK + at..];
                kernels.gemm(queries, head_dim, rows, panel, scores, BLOCK, GEMM_COLS);
            }
        }
        let of_queries = scores
            .chunks_exact_mut(BLOCK)
            .zip(sums.chunks_exact_mut(value_dim))
            .zip(stats.chunks_exact_mut(2));
        for (index, ((scores, sums), stats)) in of_queries.enumerate() {
            let (token, head) = (tokens.start + index / shared, heads.start + index % shared);
            // The scores before this one are weights by now.
            let mut done = 0;
            for some in seen(token).1 {
                let own = some.start.max(first)..some.end.min(end);
                if own.is_empty() {
                    continue;
                }
                let at = own.start - first..own.end - first;
                scores[done..at.start].fill(0.0);
                let (before, rest) = scores.split_at_mut(at.start);
                let scores = &mut rest[..at.len()];
                query.adjust(part, spec, (token, head), own.start, scores);
                let (top, sum) = kernels.softmax_part(scores, stats[0]);
                if top > stats[0] {
                    let fade = softmax_power(stats[0] - top);
                    sums.iter_mut().for_each(|sum| *sum *= fade);
                    before[..done].iter_mut().for_each(|share| *share *= fade);
                    stats[0] = top;
                    stats[1] *= fade;
                }
                stats[1] += sum;
                done = at.end;
            }
            scores[done..].fill(0.0);
        }
        kv.for_each_run(layer, kv_head, first, end, |position, _, values| {
            kernels.widen_rows(
                values,
                value_dim,
                &mut unpacked[(position - first) * value_dim..],
            );
            sums_turned |= values.rotated();
        });
        for at in (0..value_dim).step_by(GEMM_COLS) {
            let cols = GEMM_COLS.min(value_dim - at);
            for group in (0..count).step_by(GEMM_ROWS) {
                let rows = GEMM_ROWS.min(count - group);
                let weights = &scores[group * BLOCK..];
                let values = (&unpacked[at..], value_dim, n);
                let sums = &mut sums[group * value_dim + at..];
                kernels.gemm_apart(weights, BLOCK, rows, values, sums, value_dim, cols);
            }
        }
        first = end;
    }
    if sums_turned {
        kernels.rotate(sums, value_dim);
    }

    for (index, (sums, stats)) in sums
        .chunks_exact(value_dim)
        .zip(stats.chunks_exact(2))
        .enumerate()
    {
        let (token, head) = (tokens.start + index / shared, heads.start + index % shared);
        let place = token * spec.out_dim() + head * value_dim;
        // SAFETY: each head of a token belongs to one unit.
        let out = unsafe { output.slice(place, value_dim) };
        let sink = query.sinks.map(|sinks| sinks[head]);
        finish(sums, stats, sink, out);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::UnsafeCell;

    use super::*;
    use crate::kernels::{available, scalar};
    use crate::model::Model;
    use crate::model::context::Context;
    use crate::model::cross::Encoded;
    use crate::model::kv::CacheType;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, TinyModel};
    use crate::threads::ThreadPool;

    /// Heads, heads that share keys and values, and widths that are no whole
    /// number of registers.
    const HEADS: (usize, usize) = (6, 2);
    const KEY: usize = 20;
    const VALUE: usize = 24;

    /// A cache with `len` random keys and values.
    fn filled(rng: &mut Rng, ty: CacheType, kernels: &'static Kernels, len: usize) -> KvCache {
        let mut kv = KvCache::new(&[(HEADS.1, KEY, VALUE)], ty, kernels);
        kv.reserve(len);
        for position in 0..len {
            let key = rng.floats(HEADS.1 * KEY, -1.0, 1.0);
            let value = rng.floats(HEADS.1 * VALUE, -1.0, 1.0);
            kv.write(0, position, &key, &value);
        }
        kv.set_len(len);
        kv
    }

    fn largest_error(got: &[f32], expected: &[f32]) -> f32 {
        assert!(expected.iter().any(|value| value.abs() > 0.01));
        let errors = got.iter().zip(expected).map(|(a, b)| (a - b).abs());
        errors.fold(0.0, |most, error| {
            // Not `max`, which passes over what is not a number.
            if error <= most { most } else { error }
        })
    }

    /// The tokens of a prompt get from the blocks what each gets alone,
    /// whatever the model does to the scores, and in any company the same
    /// bits.
    #[test]
    fn blocks_give_what_tokens_get_alone() {
        let model = Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap();
        let mut spec = model.config().layers[0].clone();
        (spec.n_head, spec.n_head_kv) = HEADS;
        (spec.head_dim, spec.value_dim) = (KEY, VALUE);
        let mut rng = Rng(41);
        // Two conversations, one far into its context and one at its start.
        // The first has a chunk that a cache of 4-bit integers packs.
        let (long, short) = (300, 3);
        let tokens = [7u32; 70];
        let q = rng.floats(tokens.len() * spec.q_dim(), -1.0, 1.0);
        let sinks = rng.floats(HEADS.0, -1.0, 1.0);
        let slopes = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01];
        let (relative, table) = (
            rng.floats(tokens.len() * HEADS.0 * 4, -1.0, 1.0),
            rng.floats(100 * 4, -1.0, 1.0),
        );
        let own_sinks = rng.floats(tokens.len() * HEADS.0, -1.0, 1.0);
        let distances = Distances::of(HEADS.0, |head, offset| {
            head as f32 * 0.1 - offset as f32 * 0.01
        });
        let plain = || Query::plain(&q, 0);
        let bias = || RelBias {
            queries: &relative,
            sinks: &own_sinks,
            table: &table,
            len: 4,
        };
        #[rustfmt::skip]
        let queries = [
            ("plain", plain()),
            ("a window", Query { window: 50, ..plain() }),
            ("a window's part", Query { window: 64, chunked: true, ..plain() }),
            ("both ways", Query { causal: false, ..plain() }),
            ("a window both ways", Query { causal: false, window: 90, ..plain() }),
            ("ahead", Query { causal: false, window: 70, ahead: true, ..plain() }),
            ("capped", Query { softcap: 1.5, ..plain() }),
            ("sinks", Query { sinks: Some(&sinks), ..plain() }),
            ("slopes", Query { slopes: &slopes, ..plain() }),
            ("distances", Query { distances: Some(&distances), ..plain() }),
            ("relative", Query { bias: Some(bias()), ..plain() }),
            ("encoded", Query { encoded: true, causal: false, ..plain() }),
            ("all by distance in a window", Query {
                window: 50,
                slopes: &slopes,
                distances: Some(&distances),
                bias: Some(bias()),
                ..plain()
            }),
        ];
        let threads = 3;
        let pool = ThreadPool::new(threads);
        let slots = Slots((0..threads).map(|_| UnsafeCell::default()).collect());
        for kernels in available() {
            let engine = Engine {
                kernels,
                pool: &pool,
                map: model.gguf().mapping(),
                adapters: model.adapters(),
                scales: &[],
                tiles: true,
            };
            for (ty, bound) in [
                (CacheType::F32, 2e-6),
                (CacheType::F16, 2e-6),
                // Alone, the queries are rounded too.
                (CacheType::Q8, 4e-3),
                (CacheType::Q4, 4e-3),
            ] {
                let mut contexts = [long, short].map(|len| {
                    let mut context = Context::new(&model, ty, 512, scalar(), None);
                    context.kv = filled(&mut rng, ty, scalar(), len + 40);
                    context.encoded = Some(Box::new(Encoded {
                        tokens: Vec::new(),
                        kv: filled(&mut rng, ty, scalar(), 77),
                        scales: Default::default(),
                    }));
                    context
                });
                let [first, second] = &mut contexts;
                let mut parts = [
                    Part::new(first, &tokens[..40]).at(long),
                    Part::new(second, &tokens[40..]).at(short),
                ];
                (parts[0].rows, parts[1].rows) = (0..40, 40..70);
                for (name, query) in &queries {
                    let what = format!("{} {ty:?} {name}", kernels.name);
                    let mut alone = vec![0.0; tokens.len() * spec.out_dim()];
                    let mut together = vec![1.0; alone.len()];
                    token_by_token(&engine, &parts, 0, &spec, query, &slots, &mut alone);
                    block_by_block(&engine, &parts, 0, &spec, query, &slots, &mut together);
                    let error = largest_error(&together, &alone);
                    assert!(error < bound, "{what}: {error}");

                    // The first tokens without the others.
                    let few = Query {
                        q: &q[..11 * spec.q_dim()],
                        bias: query.bias.as_ref().map(|_| bias()),
                        ..*query
                    };
                    let mut own = vec![1.0; 11 * spec.out_dim()];
                    block_by_block(&engine, &parts, 0, &spec, &few, &slots, &mut own);
                    assert_eq!(own, together[..own.len()], "{what}");
                }
            }
        }
    }

    /// The same for prompts that are read whole, of whose rows some do not see
    /// all, against the sums as they are defined.
    #[test]
    fn rows_see_what_they_may_of_a_whole_prompt() {
        let model = Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap();
        let mut spec = model.config().layers[0].clone();
        (spec.n_head, spec.n_head_kv) = HEADS;
        (spec.head_dim, spec.value_dim) = (KEY, VALUE);
        let mut rng = Rng(43);
        // Longer than a block and than a chunk of the cache.
        let len = 330;
        let tokens = vec![7u32; len];
        let floats = |rng: &mut Rng, width: usize| rng.floats(len * width, -1.0, 1.0);
        let q = floats(&mut rng, spec.q_dim());
        let (keys, values) = (
            floats(&mut rng, HEADS.1 * KEY),
            floats(&mut rng, HEADS.1 * VALUE),
        );
        let first = [1, 5, 300, len].map(Sight::First);
        // Groups of one row, of few, and longer than a block.
        let groups: [(usize, &[usize]); 4] = [
            (9, &[10, 13, 40, 300, len]),
            (280, &[290, 291, len]),
            (1, &[len]),
            (0, &[20, len]),
        ];
        let groups = groups.map(|(first, ends)| Sight::Groups(first, ends));
        let sights = [Sight::All].into_iter().chain(first).chain(groups);
        // The rule once more, a row at a time.
        let sees = |sight: Sight<'_>, row: usize, other: usize| match sight {
            Sight::All => true,
            Sight::First(count) => row >= count || other < count,
            Sight::Groups(first, ends) => {
                let group = |row: usize| ends.iter().filter(|&&end| end <= row).count();
                row < first || other < first || group(row) == group(other)
            }
        };
        let query = Query {
            causal: false,
            ..Query::plain(&q, 0)
        };
        let pool = ThreadPool::new(3);
        let slots = Slots((0..3).map(|_| UnsafeCell::default()).collect());
        for kernels in available() {
            let engine = Engine {
                kernels,
                pool: &pool,
                map: model.gguf().mapping(),
                adapters: model.adapters(),
                scales: &[],
                tiles: true,
            };
            for sight in sights.clone() {
                let mut context = Context::new(&model, CacheType::F32, 512, scalar(), None);
                let mut kv = KvCache::new(&[(HEADS.1, KEY, VALUE)], CacheType::F32, scalar());
                kv.reserve(len);
                let rows = keys
                    .chunks(HEADS.1 * KEY)
                    .zip(values.chunks(HEADS.1 * VALUE));
                for (position, (key, value)) in rows.enumerate() {
                    kv.write(0, position, key, value);
                }
                kv.set_len(len);
                context.kv = kv;
                let mut parts = [Part::new(&mut context, &tokens).at(0).seeing(sight)];
                parts[0].rows = 0..len;
                let mut expected = vec![0.0f32; len * spec.out_dim()];
                for (row, out) in expected.chunks_mut(spec.out_dim()).enumerate() {
                    for (head, out) in out.chunks_mut(VALUE).enumerate() {
                        let own = &q[row * spec.q_dim() + head * KEY..][..KEY];
                        let shared = head / (HEADS.0 / HEADS.1);
                        let seen = (0..len).filter(|&other| sees(sight, row, other));
                        let weights: Vec<(usize, f64)> = seen
                            .map(|other| {
                                let key = &keys[(other * HEADS.1 + shared) * KEY..][..KEY];
                                let score: f32 = own.iter().zip(key).map(|(a, b)| a * b).sum();
                                (other, f64::from(score * spec.attention_scale).exp())
                            })
                            .collect();
                        let total: f64 = weights.iter().map(|(_, weight)| weight).sum();
                        for (other, weight) in weights {
                            let value = &values[(other * HEADS.1 + shared) * VALUE..][..VALUE];
                            for (out, value) in out.iter_mut().zip(value) {
                                *out += (weight / total) as f32 * value;
                            }
                        }
                    }
                }
                let mut alone = vec![0.0; expected.len()];
                let mut together = vec![1.0; expected.len()];
                token_by_token(&engine, &parts, 0, &spec, &query, &slots, &mut alone);
                block_by_block(&engine, &parts, 0, &spec, &query, &slots, &mut together);
                for (way, got) in [("tokens", &alone), ("blocks", &together)] {
                    let error = largest_error(got, &expected);
                    assert!(error < 1e-5, "{} {sight:?} {way}: {error}", kernels.name);
                }
            }
        }
    }
}
