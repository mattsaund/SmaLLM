//! What LoRA adapters add to products on a device.
//!
//! An adapter adds `B (A x)` times a factor to the product `W x`. Its two narrow
//! matrices are loaded beside the model's, and the same shaders multiply by them, so
//! every block that has its products made by [`Recorder::multiply`] or as tiles has
//! adapters as well.
//!
//! `A x` does not need `W x`, so a device makes both at the same time. What `B` makes
//! of `A x` joins the product after that. Products that run beside each other, as those
//! of queries, keys and values do, are held together ([`Recorder::hold`]): first all of
//! theirs with all of `A`, then all of `B`. An adapter costs them one more wait then, and
//! not one for each.
//!
//! How much of an adapter is added is part of what a program is recorded for, so
//! conversations with other scales have programs of their own. An adapter that is left
//! out costs nothing.

use std::ops::Range;

use super::load::DeviceMatrix;
use super::record::{Input, Output, Parts, Recorder, tiles};
use crate::gpu::program::Span;

/// Products that are held together at most: those of queries, keys, values and the gates
/// of attention. More of them are only slower.
const TOGETHER: usize = 4;

/// What one adapter adds to a matrix.
#[derive(Clone, Debug)]
pub struct Addition {
    /// From the input to the rank, and from there to the output.
    pub a: DeviceMatrix,
    pub b: DeviceMatrix,
    /// The number of the adapter, and its factor at scale 1.
    pub adapter: usize,
    pub gain: f32,
}

impl Addition {
    /// What it adds to some rows of the matrix.
    pub fn part(&self, rows: &Range<usize>) -> Addition {
        Addition {
            b: self.b.part(rows.clone()),
            ..self.clone()
        }
    }

    /// Floats of a row between the two products. They are whole groups of 32, since `a`
    /// has rows of zeros after those of the rank.
    pub fn width(&self) -> usize {
        self.a.rows
    }
}

/// Floats that batches of `batch` rows, or tiles of `rows` ones, take between the two
/// products of adapters, where one matrix has `width` floats of a row there.
pub fn room_between(width: usize, batch: usize, rows: usize) -> usize {
    TOGETHER * width * batch.max(rows / 2)
}

/// The second product of an adapter, which waits for the first one and for what it is
/// added to.
pub struct Held {
    b: DeviceMatrix,
    between: Span,
    y: Span,
    factor: f32,
    /// The gains of the next norm, where the sum is stored again times those.
    next: Option<Span>,
    count: usize,
    stride: usize,
    tiled: bool,
}

/// What a recorder knows of adapters.
pub struct Adding<'a> {
    /// How much of each adapter is added.
    scales: &'a [f32],
    held: Vec<Held>,
    /// Whether products go on that run beside each other.
    holds: bool,
    /// Floats of the memory between two products that are in use.
    used: usize,
}

impl<'a> Adding<'a> {
    /// Nothing yet, for adapters of these scales.
    pub fn new(scales: &'a [f32]) -> Adding<'a> {
        Adding {
            scales,
            held: Vec::new(),
            holds: false,
            used: 0,
        }
    }
}

impl Recorder<'_> {
    /// From here on, what adapters add to products waits for [`release`](Self::release).
    /// Nothing may read those products before.
    pub(super) fn hold(&mut self) {
        self.adding.holds = true;
    }

    /// Adds what adapters make to all products since [`hold`](Self::hold).
    pub(super) fn release(&mut self) {
        self.adding.holds = false;
        self.add_held();
    }

    /// The adapters that are added to a matrix, with what their products are multiplied
    /// by.
    fn added_to(&self, matrix: &DeviceMatrix) -> Vec<(Addition, f32)> {
        let scales = self.adding.scales;
        let strength = |added: &Addition| {
            let scale = scales.get(added.adapter).copied().unwrap_or(0.0);
            added.gain * scale
        };
        let additions = matrix.additions.iter();
        let additions = additions.map(|added| (added.clone(), strength(added)));
        additions.filter(|(_, gain)| *gain != 0.0).collect()
    }

    /// Multiplies a matrix, with what adapters add to it, by the rows of `input`. Rows of
    /// the result are `stride` floats apart.
    pub(super) fn multiply(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        output: Output,
        count: usize,
        stride: usize,
    ) {
        let additions = self.added_to(matrix);
        if additions.is_empty() {
            return self.product(matrix, input, output, count, stride);
        }
        // What is stored again times the gains of the next norm is the whole sum, so the
        // last one that adds to it does that.
        let (y, factor, next, own) = match output {
            Output::Write(y) => (y, 1.0, None, output),
            Output::Add(y, factor, next) => (y, factor, next, Output::Add(y, factor, None)),
            Output::Logits(y, factor, cap) => {
                debug_assert_eq!(cap, 0.0, "a cap comes after all that is added");
                (y, factor, None, output)
            }
        };
        self.product(matrix, input, own, count, stride);
        let last = additions.len() - 1;
        for (index, (added, gain)) in additions.into_iter().enumerate() {
            let width = added.width();
            let between = self.between(count * width);
            let to = Output::Write(between);
            self.product(&added.a, input, to, count, width);
            self.adding.held.push(Held {
                b: added.b,
                between,
                y,
                factor: factor * gain,
                next: next.filter(|_| index == last),
                count,
                stride,
                tiled: false,
            });
        }
        if !self.adding.holds {
            self.add_held();
        }
    }

    /// The product with many rows, which are tiles, and with what adapters add to it. The
    /// columns of the matrix are split into up to `most` ranges. `beside` products of about
    /// this size do not wait for each other.
    pub(super) fn many_beside(
        &mut self,
        beside: usize,
        matrix: &DeviceMatrix,
        (x, y): (Span, Span),
        (count, stride): (usize, usize),
        most: usize,
    ) -> Parts {
        let units = self.units();
        let sizes = (count, stride);
        let parts = units.multiply(&mut self.program, matrix, (x, y), sizes, (most, beside));
        for (added, factor) in self.added_to(matrix) {
            let width = added.width();
            let between = self.between(tiles(count, width));
            let (spans, sizes) = ((x, between), (count, width));
            units.multiply(&mut self.program, &added.a, spans, sizes, (1, beside));
            self.adding.held.push(Held {
                b: added.b,
                between,
                // Of results in ranges, the first one takes it.
                y,
                factor,
                next: None,
                count,
                stride,
                tiled: true,
            });
        }
        if !self.adding.holds {
            self.add_held();
        }
        parts
    }

    /// Memory for `floats` floats between two products.
    fn between(&mut self, floats: usize) -> Span {
        let all = self.scratch.between;
        if 4 * (self.adding.used + floats) as u64 > all.bytes {
            // What is there is used up before anything is written over it.
            self.add_held();
        }
        let between = all.floats(self.adding.used, floats);
        self.adding.used += floats;
        between
    }

    /// Adds what is held to the products.
    fn add_held(&mut self) {
        for held in std::mem::take(&mut self.adding.held) {
            let (spans, sizes) = ((held.between, held.y), (held.count, held.stride));
            if held.tiled {
                let units = self.units();
                units.add(&mut self.program, &held.b, spans, sizes, held.factor);
                continue;
            }
            let input = Input::Plain(held.between);
            let output = Output::Add(held.y, held.factor, held.next);
            self.product(&held.b, input, output, held.count, held.stride);
        }
        self.adding.used = 0;
    }
}
