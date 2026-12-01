//! Attention over cached rows that every head of a layer shares.
//!
//! In latent attention and in DeepSeek V4's, a position keeps one row for
//! all heads, which is key and value in one. A token attends to all earlier
//! positions, to a window of them, or to rows that an indexer chose, and to
//! rows of more than one cache slot in DeepSeek V4. Only these are read.

use std::ops::Range;

use super::indexer::{Selection, held};
use super::{INLINE_ATTENTION_WORK, Part, SharedOutput, Slots, part_of};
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
    fn of<'s>(&'s self, row: usize, position: usize, own: &'s mut Range<u32>) -> &'s [Range<u32>] {
        let rows = match self {
            Seen::All(ratio) => 0..(position + 1) / ratio,
            Seen::Window(window) => (position + 1).saturating_sub(*window)..position + 1,
            Seen::Chosen(selection) => return selection.of(row, 0),
        };
        *own = rows.start as u32..rows.end as u32;
        std::slice::from_ref(own)
    }

    /// How many rows a token attends to at most, in a context of `len`
    /// positions.
    fn most(&self, len: usize) -> usize {
        match self {
            Seen::All(ratio) => len / ratio,
            Seen::Window(window) => len.min(*window),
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

/// Computes attention for every token and head of `query`, and writes what
/// they attended to in the layout of the queries.
///
/// Every head reads the same rows, so a unit of work takes a token and a few
/// heads: the score kernel takes up to four queries in one pass over the
/// rows. When there are few tokens, as in generation, units get fewer heads
/// so that every thread has work.
pub(super) fn attend_rows(
    engine: &Engine<'_>,
    parts: &[Part<'_>],
    query: &SharedQuery<'_>,
    slots: &Slots,
    out: &mut [f32],
) {
    let (kernels, n_head, width) = (engine.kernels, query.n_head, query.width);
    let tokens = query.q.len() / (n_head * width);
    let per_unit = (tokens * n_head / engine.pool.threads()).clamp(1, 4);
    let chunks = n_head.div_ceil(per_unit);
    let output = SharedOutput(out.as_mut_ptr());

    let unit = |index: usize, slot: usize| {
        let (token, chunk) = (index / chunks, index % chunks);
        let heads = chunk * per_unit..((chunk + 1) * per_unit).min(n_head);
        let row = query.first_row + token;
        let part = part_of(parts, row);
        let (kv, position) = (&part.context.kv, part.position(row));
        let start = (token * n_head + heads.start) * width;
        let len = heads.len() * width;

        // SAFETY: this thread is the only user of its slot, and this unit
        // the only writer of its slice of the output.
        let (scores, scaled) = unsafe { &mut *slots.0[slot].get() };
        let out = unsafe { output.slice(start, len) };
        out.fill(0.0);

        // Each head's scores, with room for its sink at the end.
        let seen = |(_, seen): &(usize, Seen<'_>)| held(seen.of(row, position, &mut (0..0)));
        let visible: usize = query.sources.iter().map(seen).sum();
        if visible == 0 {
            return;
        }
        let stride = visible + usize::from(query.sinks.is_some());
        scaled.clear();
        scaled.extend(
            query.q[start..start + len]
                .iter()
                .map(|value| value * query.scale),
        );
        scores.clear();
        scores.resize(heads.len() * stride, 0.0);
        let (mut before, mut own) = (0, 0..0);
        for (slot, seen) in query.sources {
            let rows = seen.of(row, position, &mut own);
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
            let rows = seen.of(row, position, &mut own);
            kv.for_each_seen(*slot, 0, rows, |at, rows, _| {
                kernels.mix_rows_any(&scores[before + at..], rows, width, out, stride);
            });
            before += held(rows);
        }
    };

    let units = tokens * chunks;
    let longest = parts
        .iter()
        .map(|part| part.first_position + part.rows.len());
    let longest = longest.max().unwrap_or(0);
    let most: usize = query
        .sources
        .iter()
        .map(|(_, seen)| seen.most(longest))
        .sum();
    let work_per_unit = 2 * most * per_unit * width;
    if units * work_per_unit <= INLINE_ATTENTION_WORK {
        (0..units).for_each(|index| unit(index, 0));
    } else {
        engine.pool.run_slotted(units, &unit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_seen_once_their_positions_are_over() {
        let of = |seen: Seen<'_>, position: usize| {
            let mut own = 0..0;
            let rows = seen.of(0, position, &mut own);
            (rows[0].clone(), seen.most(position + 1))
        };
        assert_eq!(of(Seen::All(1), 6), (0..7, 7));
        assert_eq!(of(Seen::All(4), 2), (0..0, 0));
        assert_eq!(of(Seen::All(4), 6), (0..1, 1));
        assert_eq!(of(Seen::All(4), 7), (0..2, 2));
        assert_eq!(of(Seen::Window(3), 1), (0..2, 2));
        assert_eq!(of(Seen::Window(3), 7), (5..8, 3));
    }
}
