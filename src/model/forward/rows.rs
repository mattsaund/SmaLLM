//! Attention over cached rows that every head of a layer shares.
//!
//! In latent attention and in DeepSeek V4's, a position keeps one row for
//! all heads, which is key and value in one. A token attends to all earlier
//! positions, to a window of them, or to rows that an indexer chose, and to
//! rows of more than one cache slot in DeepSeek V4. Only these are read.

use std::ops::Range;

use super::indexer::{Selection, held};
use super::{INLINE_ATTENTION_WORK, Part, SharedOutput, Slots, part_of};
use crate::kernels::exp_approx;
use crate::model::matmul::Engine;

/// Which rows of a cache slot each token of a batch attends to.
#[derive(Clone, Copy)]
pub(super) enum Seen<'a> {
    /// All that are over with its position, where a row stands for so many
    /// positions.
    All(usize),
    /// Those of the last so many positions, its own included.
    Window(usize),
    /// What an indexer chose.
    Chosen(&'a Selection),
}

impl Seen<'_> {
    /// The rows that row `row` of the batch attends to, which is at
    /// `position`. `own` holds them where they are one range.
    ///
    /// `span` holds the places of the row's part when the part sees itself
    /// both ways, as DeepSeek V4's image does. Its window reaches back to
    /// the part's start, where that is further, and on to its end: what
    /// DeepSeek's `get_window_topk_idxs_visible` gives.
    fn of<'s>(
        &'s self,
        row: usize,
        position: usize,
        span: Option<&Range<usize>>,
        own: &'s mut Range<u32>,
    ) -> &'s [Range<u32>] {
        let rows = match self {
            Seen::All(ratio) => 0..(position + 1) / ratio,
            Seen::Window(window) => {
                let rows = (position + 1).saturating_sub(*window)..position + 1;
                match span {
                    Some(span) => rows.start.min(span.start)..span.end,
                    None => rows,
                }
            }
            Seen::Chosen(selection) => return selection.of(row, 0),
        };
        *own = rows.start as u32..rows.end as u32;
        std::slice::from_ref(own)
    }

    /// How many rows a token attends to at most, in a context of `len`
    /// positions, where the longest part that sees itself both ways has
    /// `span` rows.
    fn most(&self, len: usize, span: usize) -> usize {
        match self {
            Seen::All(ratio) => len / ratio,
            Seen::Window(window) => len.min(*window + span),
            Seen::Chosen(selection) => selection.most(),
        }
    }
}

/// The queries of one attention call over shared rows.
pub(super) struct SharedQuery<'a> {
    /// One row per token, all heads side by side.
    pub q: &'a [f32],
    /// The row of the batch that the first one belongs to.
    pub first_row: usize,
    pub n_head: usize,
    /// Width of a query and of a cached row.
    pub width: usize,
    /// Multiplier on the scores.
    pub scale: f32,
    /// A score of each head that joins the softmax with nothing behind it.
    pub sinks: Option<&'a [f32]>,
    /// The cache slots that are read, and which rows of each.
    pub sources: &'a [(usize, Seen<'a>)],
}

/// Rows in a block of a long attention row. A token that sees more rows than
/// this takes them a block at a time: each block's scores get a softmax of
/// their own, and the blocks are merged in order ([`merge`]). Generating
/// one token, threads can then share its rows instead of each reading all
/// of them for a few heads, and a token's result is the same whatever its
/// batch and however many threads there are. A token that sees fewer rows
/// takes one softmax over all of them, as before blocks.
const BLOCK: usize = 256;

/// Computes attention for every token and head of `query`, and writes what
/// they attended to in the layout of the queries.
///
/// Every head reads the same rows, so a unit of work takes a token and a few
/// heads: the score kernel takes up to four queries in one pass over the
/// rows. When there are fewer tokens than threads, as in generation, and
/// they see more than a block of rows of one run, units take a block of
/// rows each, with as many heads as leave every thread some work, and the
/// blocks are merged after. `partials` holds what the blocks give then.
pub(super) fn attend_rows(
    engine: &Engine<'_>,
    parts: &[Part<'_>],
    query: &SharedQuery<'_>,
    slots: &Slots,
    partials: &mut Vec<f32>,
    out: &mut [f32],
) {
    let (n_head, width) = (query.n_head, query.width);
    let tokens = query.q.len() / (n_head * width);
    let threads = engine.pool.threads();
    let longest = parts
        .iter()
        .map(|part| part.first_position + part.rows.len());
    let longest = longest.max().unwrap_or(0);
    let together = parts.iter().filter(|part| part.together);
    let span = together.map(|part| part.rows.len()).max().unwrap_or(0);
    let most: usize = query
        .sources
        .iter()
        .map(|(_, seen)| seen.most(longest, span))
        .sum();
    // Blocks need every token's rows to be one run of one slot.
    let runs = matches!(query.sources, [(_, Seen::All(_) | Seen::Window(_))]);
    let blocks = if runs { most.div_ceil(BLOCK).max(1) } else { 1 };
    let split = blocks > 1 && tokens < threads;
    let units_of_rows = if split { blocks } else { 1 };
    let per_unit = match split {
        true => (tokens * blocks * n_head / threads).clamp(1, n_head),
        false => (tokens * n_head / threads).clamp(1, 4),
    };
    let chunks = n_head.div_ceil(per_unit);
    let output = SharedOutput(out.as_mut_ptr());
    let partial_size = n_head * (width + 2);
    if split {
        partials.clear();
        partials.resize(tokens * blocks * partial_size, 0.0);
    }
    let shared = SharedOutput(partials.as_mut_ptr());
    // All caches of a pass are of one type.
    let slot = query.sources.first().map(|(slot, _)| *slot);
    let kv = parts.first().map(|part| &part.context.kv);
    let job = RowsJob {
        engine,
        parts,
        query,
        slots,
        rotated: kv.zip(slot).is_some_and(|(kv, slot)| kv.rotates(slot)),
    };

    let unit = |index: usize, slot: usize| {
        let (index, block) = (index / units_of_rows, index % units_of_rows);
        let (token, chunk) = (index / chunks, index % chunks);
        let heads = chunk * per_unit..((chunk + 1) * per_unit).min(n_head);
        let start = (token * n_head + heads.start) * width;
        // SAFETY: this unit is the only writer of its heads' rows of the
        // output and of their part of its block's partials.
        let out = unsafe { output.slice(start, heads.len() * width) };
        let place = (token * blocks + block) * partial_size;
        let partial = split.then(|| unsafe {
            let acc = shared.slice(place + heads.start * width, heads.len() * width);
            let at = place + n_head * width + 2 * heads.start;
            (acc, shared.slice(at, 2 * heads.len()))
        });
        job.run(token, heads, block, slot, out, partial);
    };

    let units = tokens * chunks * units_of_rows;
    let work_per_unit = 2 * most.div_ceil(units_of_rows) * per_unit * width;
    if units * work_per_unit <= INLINE_ATTENTION_WORK {
        (0..units).for_each(|index| unit(index, 0));
    } else {
        engine.pool.run_slotted(units, &unit);
    }
    if split {
        job.merge_partials(partials, blocks, out);
    }
}

/// What every unit of [`attend_rows`] reads.
struct RowsJob<'a, 'p> {
    engine: &'a Engine<'a>,
    parts: &'a [Part<'p>],
    query: &'a SharedQuery<'a>,
    slots: &'a Slots,
    /// The cache keeps the rows rotated, and so are sums of them.
    rotated: bool,
}

impl RowsJob<'_, '_> {
    /// Turns sums of rows back, if the cache keeps the rows rotated.
    fn turn_back(&self, sums: &mut [f32]) {
        if self.rotated {
            self.engine.kernels.rotate(sums, self.query.width);
        }
    }

    /// Attention of `heads` of `token`. Without `partial`, all of it, into
    /// `out`. With it, block `block` of the token's rows, whose partials go
    /// there, unless the token sees one block or fewer, whose result goes to
    /// `out` from the unit of block 0.
    fn run(
        &self,
        token: usize,
        heads: Range<usize>,
        block: usize,
        slot: usize,
        out: &mut [f32],
        partial: Option<(&mut [f32], &mut [f32])>,
    ) {
        let (query, kernels, width) = (self.query, self.engine.kernels, self.query.width);
        let row = query.first_row + token;
        let part = part_of(self.parts, row);
        let (kv, position) = (&part.context.kv, part.position(row));
        let span = part.span();
        let span = span.as_ref();
        let start = (token * query.n_head + heads.start) * width;
        let len = heads.len() * width;
        let seen = |(_, seen): &(usize, Seen<'_>)| held(seen.of(row, position, span, &mut (0..0)));
        let visible: usize = query.sources.iter().map(seen).sum();
        let blocks = visible.div_ceil(BLOCK);
        let long = matches!(query.sources, [(_, Seen::All(_) | Seen::Window(_))]) && blocks > 1;
        if partial.is_some() && (long && block >= blocks || !long && block > 0) {
            return;
        }
        if !long {
            out.fill(0.0);
        }
        if visible == 0 {
            return;
        }

        // SAFETY: this thread is the only user of its slot.
        let (scores, scaled) = unsafe { &mut *self.slots.0[slot].get() };
        scaled.clear();
        scaled.extend(
            query.q[start..start + len]
                .iter()
                .map(|value| value * query.scale),
        );
        if long {
            let (source, seen) = &query.sources[0];
            let run = seen.of(row, position, span, &mut (0..0))[0].clone();
            let block_rows = |b: usize| {
                let first = run.start + (b * BLOCK) as u32;
                first..run.end.min(first + BLOCK as u32)
            };
            let n = heads.len();
            if let Some((acc, stats)) = partial {
                scores.clear();
                scores.resize(n * BLOCK, 0.0);
                let rows = block_rows(block);
                block_partials(
                    kernels, kv, *source, rows, scaled, width, scores, acc, stats,
                );
                return;
            }
            // Every block of the token here, merged as they come, as
            // `merge_partials` merges them when units took them apart.
            scores.clear();
            scores.resize(n * BLOCK + 2 * n * (width + 2), 0.0);
            let (block_scores, rest) = scores.split_at_mut(n * BLOCK);
            let (state, next) = rest.split_at_mut(n * (width + 2));
            let (state_acc, state_stats) = state.split_at_mut(n * width);
            let (next_acc, next_stats) = next.split_at_mut(n * width);
            for b in 0..blocks {
                let (acc, stats) = match b {
                    0 => (&mut *state_acc, &mut *state_stats),
                    _ => (&mut *next_acc, &mut *next_stats),
                };
                let rows = block_rows(b);
                block_partials(
                    kernels,
                    kv,
                    *source,
                    rows,
                    scaled,
                    width,
                    block_scores,
                    acc,
                    stats,
                );
                if b > 0 {
                    for h in 0..n {
                        let (acc, at) = (&mut state_acc[h * width..(h + 1) * width], 2 * h);
                        let next = (
                            &next_acc[h * width..(h + 1) * width],
                            &next_stats[at..at + 2],
                        );
                        merge(acc, &mut state_stats[at..at + 2], next);
                    }
                }
            }
            for (h, head) in heads.enumerate() {
                let sink = query.sinks.map(|sinks| sinks[head]);
                let (acc, at) = (&state_acc[h * width..(h + 1) * width], 2 * h);
                finish(
                    acc,
                    &state_stats[at..at + 2],
                    sink,
                    &mut out[h * width..(h + 1) * width],
                );
            }
            self.turn_back(out);
            return;
        }

        // Each head's scores, with room for its sink at the end.
        let stride = visible + usize::from(query.sinks.is_some());
        scores.clear();
        scores.resize(heads.len() * stride, 0.0);
        let (mut before, mut own) = (0, 0..0);
        for (slot, seen) in query.sources {
            let rows = seen.of(row, position, span, &mut own);
            kv.for_each_seen(*slot, 0, rows, |at, rows, _| {
                kernels.dot_rows_any(scaled, rows, width, &mut scores[before + at..], stride);
            });
            before += held(rows);
        }
        for (head, scores) in heads.zip(scores.chunks_exact_mut(stride)) {
            if let Some(sinks) = query.sinks {
                scores[visible] = sinks[head];
            }
            kernels.softmax(scores);
        }
        // The rows serve as values.
        let (mut before, mut own) = (0, 0..0);
        for (slot, seen) in query.sources {
            let rows = seen.of(row, position, span, &mut own);
            kv.for_each_seen(*slot, 0, rows, |at, rows, _| {
                kernels.mix_rows_any(&scores[before + at..], rows, width, out, stride);
            });
            before += held(rows);
        }
        self.turn_back(out);
    }

    /// Merges the blocks that units computed apart, in order, for every
    /// token that sees more than one, and writes each head's result.
    fn merge_partials(&self, partials: &[f32], blocks: usize, out: &mut [f32]) {
        let (query, width, n_head) = (self.query, self.query.width, self.query.n_head);
        let partial_size = n_head * (width + 2);
        let tokens = query.q.len() / (n_head * width);
        let mut state = vec![0.0f32; width + 2];
        for token in 0..tokens {
            let row = query.first_row + token;
            let part = part_of(self.parts, row);
            let position = part.position(row);
            let span = part.span();
            let span = span.as_ref();
            let seen =
                |(_, seen): &(usize, Seen<'_>)| held(seen.of(row, position, span, &mut (0..0)));
            let visible: usize = query.sources.iter().map(seen).sum();
            let count = visible.div_ceil(BLOCK);
            if count <= 1 {
                continue;
            }
            for head in 0..n_head {
                let of = |b: usize| {
                    let place = (token * blocks + b) * partial_size;
                    let acc = &partials[place + head * width..place + (head + 1) * width];
                    let at = place + n_head * width + 2 * head;
                    (acc, &partials[at..at + 2])
                };
                let (acc, stats) = state.split_at_mut(width);
                let first = of(0);
                acc.copy_from_slice(first.0);
                stats.copy_from_slice(first.1);
                for b in 1..count {
                    merge(acc, stats, of(b));
                }
                let sink = query.sinks.map(|sinks| sinks[head]);
                let at = (token * n_head + head) * width;
                let out = &mut out[at..at + width];
                finish(acc, stats, sink, out);
                self.turn_back(out);
            }
        }
    }
}

/// Scores the rows `rows` of cache slot `source` against the scaled queries
/// of a unit's heads, and writes what they give each head: the rows
/// weighted by the exponentials of the scores less the largest, to `acc`,
/// `width` floats a head, and the largest score and the sum of those
/// exponentials to `stats`, two floats a head. `scores` has room for the
/// scores of a block for every head.
#[allow(clippy::too_many_arguments)]
fn block_partials(
    kernels: &crate::kernels::Kernels,
    kv: &crate::model::kv::KvCache,
    source: usize,
    rows: Range<u32>,
    scaled: &[f32],
    width: usize,
    scores: &mut [f32],
    acc: &mut [f32],
    stats: &mut [f32],
) {
    let n = rows.len();
    let heads = scaled.len() / width;
    let scores = &mut scores[..heads * n];
    let rows = std::slice::from_ref(&rows);
    kv.for_each_seen(source, 0, rows, |at, block, _| {
        kernels.dot_rows_any(scaled, block, width, &mut scores[at..], n);
    });
    for (scores, stats) in scores.chunks_exact_mut(n).zip(stats.chunks_exact_mut(2)) {
        let top = scores
            .iter()
            .fold(f32::NEG_INFINITY, |top, &score| top.max(score));
        // A loop of its own, so that the exponentials are computed in
        // vectors, and their sum in eight lanes, always in this order.
        for score in scores.iter_mut() {
            *score = exp_approx(*score - top);
        }
        let mut lanes = [0.0f32; 8];
        let mut groups = scores.chunks_exact(8);
        for group in &mut groups {
            for (lane, value) in lanes.iter_mut().zip(group) {
                *lane += value;
            }
        }
        let rest: f32 = groups.remainder().iter().sum();
        let [a, b, c, d, e, f, g, h] = lanes;
        stats[0] = top;
        stats[1] = (((a + e) + (c + g)) + ((b + f) + (d + h))) + rest;
    }
    acc.fill(0.0);
    kv.for_each_seen(source, 0, rows, |at, block, _| {
        kernels.mix_rows_any(&scores[at..], block, width, acc, n);
    });
}

/// Merges a head's next block into what it has: each side is scaled down to
/// the larger of the two largest scores. `stats` and the next block's are
/// `[largest score, sum of exponentials]`.
fn merge(acc: &mut [f32], stats: &mut [f32], (next_acc, next_stats): (&[f32], &[f32])) {
    let top = stats[0].max(next_stats[0]);
    let (mine, theirs) = (exp_approx(stats[0] - top), exp_approx(next_stats[0] - top));
    stats[0] = top;
    stats[1] = stats[1] * mine + next_stats[1] * theirs;
    for (value, next) in acc.iter_mut().zip(next_acc) {
        *value = *value * mine + next * theirs;
    }
}

/// A head's attended row from its merged blocks, with its sink, a score that
/// joins the softmax with nothing behind it.
pub(super) fn finish(acc: &[f32], stats: &[f32], sink: Option<f32>, out: &mut [f32]) {
    let (mut scale, mut sum) = (1.0, stats[1]);
    if let Some(sink) = sink {
        let top = stats[0].max(sink);
        scale = exp_approx(stats[0] - top);
        sum = sum * scale + exp_approx(sink - top);
    }
    let factor = scale / sum;
    for (out, value) in out.iter_mut().zip(acc) {
        *out = value * factor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_seen_once_their_positions_are_over() {
        let of = |seen: Seen<'_>, position: usize| {
            let mut own = 0..0;
            let rows = seen.of(0, position, None, &mut own);
            (rows[0].clone(), seen.most(position + 1, 0))
        };
        assert_eq!(of(Seen::All(1), 6), (0..7, 7));
        assert_eq!(of(Seen::All(4), 2), (0..0, 0));
        assert_eq!(of(Seen::All(4), 6), (0..1, 1));
        assert_eq!(of(Seen::All(4), 7), (0..2, 2));
        assert_eq!(of(Seen::Window(3), 1), (0..2, 2));
        assert_eq!(of(Seen::Window(3), 7), (5..8, 3));
    }

    #[test]
    fn a_span_that_sees_itself_widens_the_window_as_deepseek_v4_does() {
        // DeepSeek's get_window_topk_idxs_visible, for a window of 3 and a
        // span from place 4 to place 11: a row sees from the window's
        // start or the span's, whichever is first, to the span's end.
        let span = 4..12;
        let of = |position: usize| {
            let mut own = 0..0;
            Seen::Window(3).of(0, position, Some(&span), &mut own)[0].clone()
        };
        assert_eq!(of(4), 2..12);
        assert_eq!(of(6), 4..12);
        assert_eq!(of(11), 4..12);
        assert_eq!(Seen::Window(3).most(100, span.len()), 11);
        // The visible matrix of DeepSeek's code, from its own formula.
        let (window, start, end) = (3i64, 4i64, 11i64);
        for idx in start..=end {
            let (left, right) = (idx - start, end - idx);
            let starts = (idx - (window - 1) - (left - (window - 1)).max(0)).max(0);
            let (first, last) = (starts as u32, (idx + right) as u32);
            assert_eq!(of(idx as usize), first..last + 1, "place {idx}");
        }
    }
}
