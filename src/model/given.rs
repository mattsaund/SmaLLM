//! The hidden states that a session gives to its draft model.
//!
//! The forward pass copies them from the rows it computes anyway. A session
//! without a draft model that reads them has none of this.

use std::ops::Range;

/// The inputs of some layers for the last tokens of a context.
pub(super) struct Given {
    /// The layers, in the order they are read in. The number of layers of the
    /// model stands for what the last one puts out.
    layers: Vec<usize>,
    /// Floats of one layer's input.
    width: usize,
    /// They are given of every token, and not only of those whose output is
    /// computed anyway.
    pub all: bool,
    /// Position of the first token that they are held of.
    first: usize,
    /// For each token the inputs of the layers, side by side.
    rows: Vec<f32>,
    /// Tokens at the end whose inputs the current batch computes.
    fresh: usize,
}

impl Given {
    pub fn new(layers: Vec<usize>, width: usize, all: bool) -> Given {
        Given {
            layers,
            width,
            all,
            first: 0,
            rows: Vec::new(),
            fresh: 0,
        }
    }

    /// Floats held for one token.
    fn stride(&self) -> usize {
        self.layers.len() * self.width
    }

    /// Tokens that they are held of.
    pub fn len(&self) -> usize {
        self.rows.len() / self.stride()
    }

    /// The first position that they are held of, or would be next.
    pub fn first(&self) -> usize {
        self.first
    }

    /// One past the last position that they are held of.
    pub fn end(&self) -> usize {
        self.first + self.len()
    }

    /// One past the last layer whose input must be there for all tokens of a
    /// batch. Zero for none.
    pub fn depth(&self) -> usize {
        match self.all {
            true => self.layers.iter().max().map_or(0, |layer| layer + 1),
            false => 0,
        }
    }

    /// The inputs for the tokens at `positions`, all of which are held.
    pub fn rows(&self, positions: Range<usize>) -> &[f32] {
        let at = |position: usize| (position - self.first) * self.stride();
        &self.rows[at(positions.start)..at(positions.end)]
    }

    /// The inputs for the last token of a context of `len`, if they are held.
    pub fn last_of(&self, len: usize) -> Option<&[f32]> {
        let last = len.checked_sub(1)?;
        let held = last >= self.first && last < self.end();
        held.then(|| self.rows(last..len))
    }

    /// Makes room for the tokens at `positions`, which a batch computes. They
    /// follow those that are held, or take their place.
    pub fn begin(&mut self, positions: Range<usize>) {
        self.fresh = positions.len();
        if positions.start != self.end() && !positions.is_empty() {
            self.rows.clear();
            self.first = positions.start;
        }
        let len = self.rows.len() + self.fresh * self.stride();
        self.rows.resize(len, 0.0);
    }

    /// Takes the input of `layer` for the tokens there was room made for. They
    /// are the last ones of `x`.
    pub fn take(&mut self, layer: usize, x: &[f32]) {
        let (width, stride) = (self.width, self.stride());
        let rows = self.rows.len() - self.fresh * stride;
        for (slot, _) in (self.layers.iter().enumerate()).filter(|(_, own)| **own == layer) {
            let x = x[x.len() - self.fresh * width..].chunks_exact(width);
            for (row, x) in self.rows[rows..].chunks_exact_mut(stride).zip(x) {
                row[slot * width..(slot + 1) * width].copy_from_slice(x);
            }
        }
    }

    /// Lets go of those before `position`.
    pub fn forget(&mut self, position: usize) {
        let gone = position.clamp(self.first, self.end()) - self.first;
        self.rows.drain(..gone * self.stride());
        self.first += gone;
    }

    /// Lets go of those from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        let stride = self.stride();
        self.rows.truncate(len.saturating_sub(self.first) * stride);
        self.first = self.first.min(len);
    }

    /// Follows tokens that move down by `by` positions, from `from` on. Those
    /// of other tokens go.
    pub fn shift(&mut self, from: usize, by: usize) {
        match self.first >= from {
            true => self.first -= by,
            false => self.truncate(0),
        }
    }
}
