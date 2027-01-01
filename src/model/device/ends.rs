//! What the rows of an encoder go through on their way from a block to the
//! model: a norm, a few rows side by side in one, and two or three maps with an
//! activation between them.
//!
//! Most encoders of images end like that, and some have such an end after blocks
//! in the middle as well. On the device they are steps of the program that runs
//! the blocks, so the rows need not come back in between. The results are tiles of
//! half floats, as those of every product are, and the CPU reads them when all
//! blocks are done.

use super::bind::bind_norm;
use super::load::{Loaded, Loader};
use super::record::{DeviceModel, DeviceNorm, Recorder, padded, tiles};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Push, Span};
use crate::model::config::Activation;
use crate::model::weights::{Linear, Norm};

/// A norm of the rows that an end of an encoder reads. It need not be of the kind
/// that the blocks have.
#[derive(Clone, Copy)]
pub(crate) struct RowNorm<'a> {
    pub norm: &'a Norm,
    /// An RMS norm rather than LayerNorm.
    pub rms: bool,
    pub eps: f32,
}

/// The weights of an end.
pub(crate) struct EndWeights<'a> {
    /// The block whose rows it reads.
    pub block: usize,
    /// So many of them that follow each other become their average, if it is more
    /// than one.
    pub averaged: usize,
    /// The norm of each of them.
    pub each: Option<RowNorm<'a>>,
    /// So many of them stand side by side in one.
    pub joined: usize,
    /// Whether the numbers at the same place of these rows stand side by side there,
    /// and not one row after the other.
    pub interleaved: bool,
    /// The norm of those.
    pub whole: Option<RowNorm<'a>>,
    /// The maps, each with the activation of what it makes.
    pub maps: Vec<(&'a Linear, Option<Activation>)>,
}

impl EndWeights<'_> {
    /// How many rows become one.
    pub fn taken(&self) -> usize {
        self.averaged.max(1) * self.joined
    }

    /// How many numbers it makes of each row that it reads, rounded up.
    pub fn made(&self) -> usize {
        let width = self.maps.last().map_or(0, |(map, _)| map.rows);
        width.div_ceil(self.taken().max(1))
    }

    /// Whether it writes over the rows that it reads.
    pub fn writes(&self) -> bool {
        self.averaged > 1 || self.each.is_some() && self.whole.is_some()
    }

    /// Whether the device can run it after one of `blocks` blocks with rows of
    /// `width` numbers.
    pub fn runs(&self, width: usize, blocks: usize) -> bool {
        // Rows that stand side by side have no room between them. Averages are written
        // over the rows, and so is a norm of each that another one follows (`writes`).
        // No later block may read those.
        let last = self.block + 1 == blocks;
        let gained = |norm: &Option<RowNorm<'_>>, width: usize| {
            let fits = |vector: &[f32]| vector.is_empty() || vector.len() == width;
            let parts = norm.map(|norm| (norm.norm, norm.rms));
            parts.is_none_or(|(norm, rms)| {
                norm.gain.len() == width && fits(&norm.bias) && !(rms && !norm.bias.is_empty())
            })
        };
        // Each map reads what the one before it makes, and nothing follows the last.
        let mut cols = self.joined * width;
        let fits = self.maps.iter().all(|(map, _)| {
            let reads = std::mem::replace(&mut cols, map.rows);
            map.matrix.cols == reads
        });
        padded(width) == width
            && self.joined > 0
            && fits
            && self.maps.last().is_some_and(|(_, after)| after.is_none())
            && !(self.interleaved && self.whole.is_some())
            && gained(&self.each, width)
            && gained(&self.whole, width * self.joined)
            && (last || !self.writes())
            && (self.averaged < 2 || self.whole.is_none())
    }

    /// Adds it to what is to be loaded.
    pub fn bind(&self, loader: &mut Loader) -> DeviceEnd {
        let norm = |loader: &mut Loader, norm: Option<RowNorm<'_>>| {
            norm.map(|norm| EndNorm {
                weights: bind_norm(loader, norm.norm),
                layer: !norm.rms,
                eps: norm.eps,
            })
        };
        let (each, whole) = (norm(loader, self.each), norm(loader, self.whole));
        let maps = self.maps.iter().enumerate().map(|(number, (map, after))| {
            // The rows are written one after the other in any case. Where a map reads
            // their numbers interleaved, its columns are put in that order.
            let map = match number == 0 && self.interleaved {
                true => loader.apart(map, self.joined),
                false => loader.matrix(map),
            };
            (map, *after)
        });
        DeviceEnd {
            block: self.block,
            averaged: self.averaged.max(1),
            each,
            joined: self.joined,
            whole,
            maps: maps.collect(),
        }
    }
}

/// A norm of an end on a device.
#[derive(Clone, Copy)]
pub struct EndNorm {
    weights: DeviceNorm,
    /// LayerNorm rather than an RMS norm.
    layer: bool,
    eps: f32,
}

/// An end of an encoder on a device, as [`EndWeights`] has it.
pub struct DeviceEnd {
    block: usize,
    averaged: usize,
    each: Option<EndNorm>,
    joined: usize,
    whole: Option<EndNorm>,
    maps: Vec<(Loaded, Option<Activation>)>,
}

impl DeviceEnd {
    /// How many numbers the rows have that it makes, without their padding.
    fn width(&self, model: &DeviceModel) -> usize {
        let last = self.maps.last().expect("the maps of an end");
        model.weights.matrix(last.0).rows
    }
}

/// Floats that the ends take for batches of up to `batch` rows: what one of them
/// reads, what it has between its maps, and what all of them make.
pub fn sizes(model: &DeviceModel, batch: usize) -> [usize; 3] {
    let mut most = [0; 3];
    for end in &model.ends {
        let count = batch.div_ceil(end.averaged * end.joined);
        let read = tiles(count, padded(model.config.n_embd) * end.joined);
        most[0] = most[0].max(read);
        for (map, _) in &end.maps {
            let width = padded(model.weights.matrix(*map).rows);
            most[1] = most[1].max(tiles(count, width));
        }
        most[2] += tiles(count, padded(end.width(model)));
    }
    most
}

/// Where an end's result is among those of all ends.
pub struct Made {
    /// In floats, as the buffers are measured.
    pub start: usize,
    pub floats: usize,
    /// Rows, and how wide they are without padding.
    pub rows: usize,
    pub width: usize,
}

/// Where the results of the ends are that read `rows` rows.
pub fn made(model: &DeviceModel, rows: usize) -> Vec<Made> {
    let mut start = 0;
    let place = |end: &DeviceEnd| {
        let width = end.width(model);
        let rows = rows / (end.averaged * end.joined);
        let floats = tiles(rows, padded(width));
        start += floats;
        Made {
            start: start - floats,
            floats,
            rows,
            width,
        }
    };
    model.ends.iter().map(place).collect()
}

impl Recorder<'_> {
    /// The ends after block `block`, which read the first `rows` rows.
    pub(super) fn ends(&mut self, block: usize, rows: usize) {
        let model = self.model;
        for (end, made) in model.ends.iter().zip(made(model, rows)) {
            if end.block != block {
                continue;
            }
            // The rows as they are, for the norm.
            self.add_pending();
            let (d, count) = (padded(model.config.n_embd), made.rows);
            let x = self.scratch.x.floats(0, rows * d);
            let read = self.scratch.h.floats(0, tiles(count, d * end.joined));
            let each = end.each.as_ref();
            match &end.whole {
                None => {
                    let rows = rows / end.averaged;
                    self.join(each, (x, d), (rows, end.averaged, end.joined), read);
                }
                Some(whole) => {
                    if each.is_some() {
                        // No block reads these rows any more.
                        self.join(each, (x, d), (rows, 1, 0), x);
                    }
                    self.join(Some(whole), (x, d * end.joined), (count, 1, 1), read);
                }
            }
            let result = self.scratch.ends.floats(made.start, made.floats);
            let (mut x, last) = (read, end.maps.len() - 1);
            for (number, (map, after)) in end.maps.iter().enumerate() {
                let matrix = model.weights.matrix(*map);
                let width = padded(matrix.rows);
                if number == last {
                    self.many(matrix, x, result, count, width);
                    continue;
                }
                let product = self.scratch.gate.floats(0, tiles(count, width));
                self.many(matrix, x, product, count, width);
                // That is stored 16 times smaller, and what the next map reads is not.
                x = self.scratch.act.floats(0, tiles(count, width));
                self.activate_tiles(product, x, *after, (count, width));
            }
            if !self.unified {
                let seen = self.scratch.seen.floats(made.start, made.floats);
                self.program.copy_out(result, seen);
            }
        }
    }

    /// Normalizes `rows` rows of floats, `width` wide, each the average of
    /// `averaged` ones. They go to `out` as tiles, with `joined` of them side by side
    /// in each row there, or as rows of floats where that is zero.
    fn join(
        &mut self,
        norm: Option<&EndNorm>,
        (x, width): (Span, usize),
        (rows, averaged, joined): (usize, usize, usize),
        out: Span,
    ) {
        let weights = &self.model.weights;
        let loaded = |vector: fn(&DeviceNorm) -> Option<Loaded>| {
            let vector = norm.and_then(|norm| vector(&norm.weights));
            vector.map(|loaded| weights.span(loaded))
        };
        let (gain, bias) = (loaded(|norm| norm.gain), loaded(|norm| norm.bias));
        // The parts of `norm.comp`.
        let parts = [
            (true, 4),
            (norm.is_some_and(|norm| norm.layer), 8),
            (bias.is_some(), 16),
            (gain.is_some(), 32),
            (norm.is_none(), 64),
            (joined > 0, 128),
        ];
        let mut constants = [0; CONSTANTS];
        constants[1] = parts.iter().filter(|part| part.0).map(|part| part.1).sum();
        constants[3] = joined as u32;
        // The averages take the place of the first rows that they are of.
        let mut writes = vec![out];
        if averaged > 1 {
            constants[4] = averaged as u32;
            writes.push(x);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&out)
                .span(&gain.unwrap_or(x))
                .span(&bias.unwrap_or(x))
                .u32(width)
                .u32(width / 4)
                .u32(width / 4)
                .u32(width / 4)
                .u32(0)
                .f32(1.0)
                .f32(norm.map_or(0.0, |norm| norm.eps))
                .f32(0.0)
                .f32(1.0),
            groups: Groups([rows as u32, 1, 1]),
            reads: vec![x],
            writes,
        });
    }
}
