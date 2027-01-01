//! What a block of a Conformer has besides that of a transformer, on a GPU.
//!
//! Many encoders of sounds are Conformers. Their blocks have a transformer's in them, with
//! half a network before attention and a convolution after it:
//!
//! ```text
//! x += half of network(norm(x))        here
//! x += attention(norm(x))              the scores may depend on distances, here
//! x += convolution(norm(x))            over the rows near each, here
//! x += half of network(norm(x))        the block's own network
//! x = norm(x)                          here, in most of them
//! ```
//!
//! `record.rs` records the maps of attention and the second network as it does those of any
//! block. What is here has two shaders of its own: `relative.comp` for attention whose
//! scores depend on how far two rows are apart, and `convolve.comp` for what comes between
//! the two maps of a convolution module. Blocks without such distances attend as
//! those of any encoder do.

use std::borrow::Cow;
use std::ops::Range;

use super::bind::bind_norm;
use super::blocks::Scaled;
use super::load::{Loaded, Loader};
use super::maps::TILE;
use super::record::{
    After, DeviceDense, DeviceLayer, DeviceNorm, Limit, Limits, Pending, Recorder, Stored, across,
    padded, tiles,
};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Push, Span};
use crate::model::config::Activation;
use crate::model::weights::{Linear, Norm};
use crate::tensor::f16::f32_to_f16;

/// What a block of a Conformer has besides that of a transformer.
pub(crate) struct ConformerWeights<'a> {
    /// Half a network before attention.
    pub first: HalfWeights<'a>,
    /// How the scores of attention depend on the distance between two rows, if they do.
    pub distances: Option<Distances<'a>>,
    pub convolution: ConvolutionWeights<'a>,
    /// The norm at the end, which gives the rows of the next block, if there is one.
    pub last: Option<&'a Norm>,
}

impl ConformerWeights<'_> {
    /// Whether the shaders can run it, where a head has `head_dim` numbers.
    pub fn runs(&self, head_dim: usize) -> bool {
        // `relative.comp` has 16 queries of a head in shared memory, twice. All devices with
        // matrix units have 32 KB of it.
        let attends = self.distances.is_none() || head_dim % TILE == 0 && head_dim <= 192;
        attends && self.convolution.out.matrix.cols % TILE == 0
    }
}

/// A network. What it makes joins the rows through `after`, which halves it.
pub(crate) struct HalfWeights<'a> {
    pub norm: &'a Norm,
    pub up: &'a Linear,
    pub gate: Option<&'a Linear>,
    pub down: &'a Linear,
    pub after: Option<Scaled<'a>>,
    /// What the rows that its maps read and make are kept between.
    pub limits: Option<Limits>,
}

/// How scores depend on the distance between two rows. With `a` to `d` from `meets`:
///
/// ```text
/// score(i, j) = (q_i * a + b) . k_j + (q_i * c + d) . p(j - i)
/// ```
pub(crate) struct Distances<'a> {
    /// What the queries are times and what is added to them, first where they meet the keys,
    /// and then where they meet the rows for the distances. Each has a number for every one
    /// of a query. They have the scale of the scores.
    pub meets: [Vec<f32>; 4],
    pub rows: DistanceRows<'a>,
    /// What scores are softly capped at.
    pub cap: Option<f32>,
}

/// The rows for the distances between two rows, `p`.
pub(crate) enum DistanceRows<'a> {
    /// These, each of `width` numbers: those of one head, which all heads share, or of all.
    /// That for a row itself is number `zero`.
    Given {
        rows: Cow<'a, [f32]>,
        width: usize,
        zero: usize,
    },
    /// What a map makes of the sines of the distances ([`Sines`]).
    Mapped(&'a Linear),
}

/// The sines of distances that maps make rows of, which all blocks have in common.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sines {
    /// Numbers of a row.
    pub width: usize,
    /// The rows for the distances from as many rows back as it is given down to as many
    /// ahead, of so many numbers each.
    pub rows: fn(usize, usize) -> Vec<f32>,
}

impl Sines {
    /// The number of the row for a row itself in the table for up to `rows` rows.
    fn zero(rows: usize) -> usize {
        rows.next_multiple_of(TILE) + TILE - 1
    }

    /// The table for the distances between up to `rows` rows, as tiles of half floats. Zeros
    /// follow, as a product is given the rows of whole workgroups.
    pub(super) fn table(&self, rows: usize) -> Vec<u8> {
        let (reach, wide) = (Sines::zero(rows), padded(self.width));
        let values = (self.rows)(reach, self.width);
        let count = 2 * (reach + 1) + across(usize::MAX);
        let mut table = vec![0; 2 * count * wide];
        for (row, values) in values.chunks(self.width).enumerate() {
            for (column, value) in values.iter().enumerate() {
                let tile = row / TILE * TILE * wide + column / TILE * TILE * TILE;
                let at = 2 * (tile + row % TILE * TILE + column % TILE);
                table[at..at + 2].copy_from_slice(&f32_to_f16(*value).to_le_bytes());
            }
        }
        table
    }
}

/// The convolution module: a map makes values and gates, each channel is convolved over the
/// rows with taps of its own, and another map takes the channels back.
pub(crate) struct ConvolutionWeights<'a> {
    pub norm: &'a Norm,
    pub gated: &'a Linear,
    /// A row of every channel's weight for each tap, and the taps before the one for a row
    /// itself.
    pub taps: Vec<f32>,
    pub before: usize,
    pub bias: Option<Vec<f32>>,
    /// The gains of an RMS norm before the activation.
    pub normed: Option<&'a [f32]>,
    pub out: &'a Linear,
    pub after: Option<Scaled<'a>>,
    /// What the rows that the first map and the last one read and make are kept between.
    pub limits: Option<[[Limit; 2]; 2]>,
}

/// The same in device memory.
pub struct DeviceConformer {
    first: DeviceHalf,
    pub(super) distances: Option<DeviceDistances>,
    convolution: DeviceConvolution,
    last: Option<DeviceNorm>,
}

struct DeviceHalf {
    norm: DeviceNorm,
    dense: DeviceDense,
    after: Option<After>,
    limits: Option<Limits>,
}

pub(super) struct DeviceDistances {
    /// The four parts of [`Distances::meets`], one after the other.
    meets: Loaded,
    rows: DeviceRows,
    cap: Option<f32>,
}

enum DeviceRows {
    Given {
        rows: Loaded,
        width: usize,
        zero: usize,
    },
    Mapped(Loaded),
}

struct DeviceConvolution {
    norm: DeviceNorm,
    gated: Loaded,
    taps: Loaded,
    channels: usize,
    /// How many taps there are, and how many of them come before the one for a row itself.
    count: usize,
    before: usize,
    bias: Option<Loaded>,
    normed: Option<Loaded>,
    out: Loaded,
    after: Option<After>,
    limits: Option<[[Limit; 2]; 2]>,
}

/// Adds rows of `width` numbers to what is to be loaded, each padded as rows in device memory
/// are.
pub(super) fn padded_rows(loader: &mut Loader, rows: &[f32], width: usize) -> Loaded {
    let mut all = vec![0.0; rows.len() / width * padded(width)];
    for (to, row) in all.chunks_mut(padded(width)).zip(rows.chunks(width)) {
        to[..width].copy_from_slice(row);
    }
    loader.floats(&all)
}

/// Adds what the output of a half of a block goes through to what is to be loaded. Its rows
/// have `width` numbers.
pub(super) fn bind_after(
    loader: &mut Loader,
    scaled: Option<Scaled<'_>>,
    width: usize,
) -> Option<After> {
    match scaled? {
        Scaled::Norm(gains) => Some(After::Norm(loader.floats(gains))),
        Scaled::Gains(gains) => Some(After::Gains(loader.floats(gains))),
        Scaled::Times(factor) => Some(After::Gains(loader.floats(&vec![factor; width]))),
        Scaled::NormTimes(gains, factor) => {
            let gains: Vec<f32> = gains.iter().map(|gain| gain * factor).collect();
            Some(After::Norm(loader.floats(&gains)))
        }
    }
}

impl DeviceConformer {
    /// Adds the weights to what is to be loaded.
    pub(super) fn bind(loader: &mut Loader, w: &ConformerWeights<'_>) -> DeviceConformer {
        let width = w.first.down.rows;
        let distances = w.distances.as_ref().map(|distances| {
            let dim = distances.meets[0].len();
            // Products in tiles are 16 times smaller than they are: the queries, the keys, and
            // the rows for the distances where a map makes them.
            let far = match distances.rows {
                DistanceRows::Mapped(_) => 16.0,
                DistanceRows::Given { .. } => 1.0,
            };
            let factors = [16.0 * 16.0, 16.0, 16.0 * far, far];
            let meets = distances.meets.iter().zip(factors);
            let meets: Vec<f32> = meets
                .flat_map(|(values, factor)| values.iter().map(move |value| value * factor))
                .collect();
            DeviceDistances {
                meets: padded_rows(loader, &meets, dim),
                rows: match &distances.rows {
                    DistanceRows::Given { rows, width, zero } => DeviceRows::Given {
                        rows: padded_rows(loader, rows, *width),
                        width: *width,
                        zero: *zero,
                    },
                    DistanceRows::Mapped(map) => DeviceRows::Mapped(loader.matrix(map)),
                },
                cap: distances.cap,
            }
        });
        let convolution = &w.convolution;
        let channels = convolution.out.matrix.cols;
        DeviceConformer {
            first: DeviceHalf {
                norm: bind_norm(loader, w.first.norm),
                dense: DeviceDense {
                    gate: w.first.gate.map(|gate| loader.matrix(gate)),
                    up: loader.matrix(w.first.up),
                    down: loader.matrix(w.first.down),
                },
                after: bind_after(loader, w.first.after, width),
                limits: w.first.limits,
            },
            distances,
            convolution: DeviceConvolution {
                norm: bind_norm(loader, convolution.norm),
                gated: loader.matrix(convolution.gated),
                taps: padded_rows(loader, &convolution.taps, channels),
                channels,
                count: convolution.taps.len() / channels,
                before: convolution.before,
                bias: convolution.bias.as_ref().map(|bias| loader.floats(bias)),
                normed: convolution.normed.map(|gains| loader.floats(gains)),
                out: loader.matrix(convolution.out),
                after: bind_after(loader, convolution.after, width),
                limits: convolution.limits,
            },
            last: w.last.map(|norm| bind_norm(loader, norm)),
        }
    }

    /// The matrix whose width says how wide the first network is.
    pub(super) fn widest(&self) -> Loaded {
        self.first.dense.up
    }

    /// The widest rows of the buffers of other mixers that a block takes for batches of up to
    /// `batch` rows, with queries that are `dim` wide: what the first map of the convolution
    /// makes, the rows for the distances, and the channels, as tiles and as floats.
    pub(super) fn widths(&self, dim: usize, batch: usize) -> [usize; 7] {
        let channels = self.convolution.channels;
        let mapped = self.distances.as_ref().map(|distances| &distances.rows);
        let far = match mapped {
            // From as many rows back to as many ahead, and the rest of the rows that a
            // workgroup makes.
            Some(DeviceRows::Mapped(_)) => {
                let rows = 2 * batch + 2 * TILE;
                (rows.next_multiple_of(across(rows)) * padded(dim)).div_ceil(batch)
            }
            _ => 0,
        };
        let normed = match self.convolution.normed {
            Some(_) => channels,
            None => 0,
        };
        [2 * channels, far, channels, 0, 0, normed, 0]
    }
}

impl Recorder<'_> {
    /// Half a network before attention. What it makes is pending.
    pub(super) fn first_half(&mut self, w: &DeviceConformer, rows: &Range<usize>) {
        let config = &self.model.config;
        let h = self
            .scratch
            .h
            .floats(0, tiles(rows.len(), padded(config.n_embd)));
        self.normalize_many(Some(&w.first.norm), rows.clone(), h);
        let limits = w.first.limits.as_ref();
        if let Some(limits) = limits {
            let shape = (rows.len(), padded(config.n_embd), Stored::Tiles);
            self.limit(limits.network, h, shape);
        }
        let how = (config.activation, 0.0, limits);
        let parts = self.dense_many(&w.first.dense, how, h, rows.len(), None);
        self.pending = Some(Pending {
            rows: rows.clone(),
            after: w.first.after,
            parts,
            scale: None,
        });
    }

    /// Attention whose scores depend on distances, from `q`, `k` and `v`, which are products
    /// in tiles, to `attended`.
    pub(super) fn attend_by_distance(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceDistances,
        (q, k, v): (Span, Span, Span),
        attended: Span,
        count: usize,
    ) {
        let (weights, scratch) = (&self.model.weights, *self.scratch);
        let spec = &layer.spec;
        let width = padded(spec.q_dim());
        let mut parts = u32::from(w.cap.is_some());
        let (distances, distance_width, zero) = match w.rows {
            DeviceRows::Given { rows, width, zero } => {
                parts |= if width == spec.head_dim { 4 } else { 0 };
                (weights.span(rows), padded(width), zero)
            }
            DeviceRows::Mapped(map) => {
                // The part of the table that so many rows need, from the beginning of a row
                // of tiles on.
                let matrix = weights.matrix(map);
                let own = Sines::zero(scratch.layer_rows);
                let first = (own + 1 - count) / TILE * TILE;
                let rows = own + count - first;
                let wide = padded(matrix.cols);
                let x = scratch.sines.floats(first * wide / 2, tiles(rows, wide));
                let made = scratch.projections[1].floats(0, tiles(rows, width));
                self.many(matrix, x, made, rows, width);
                parts |= 2;
                (made, width, own - first)
            }
        };
        let mut constants = [0; CONSTANTS];
        constants[1] = spec.head_dim as u32;
        constants[2] = parts;
        constants[3] = 128 / self.subgroup;
        let places = match layer.windowed {
            true => scratch.windows,
            false => scratch.rows,
        };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Relative,
            constants,
            push: Push::new()
                .span(&q)
                .span(&k)
                .span(&v)
                .span(&attended)
                .span(&places)
                .span(&weights.span(w.meets))
                .span(&distances)
                .u32(width)
                .u32(distance_width)
                .u32(zero)
                .u32(count)
                .f32(w.cap.unwrap_or(0.0)),
            groups: Groups([spec.n_head as u32, count.div_ceil(TILE) as u32, 1]),
            reads: vec![q, k, v, distances],
            writes: vec![attended],
        });
    }

    /// The convolution module. What it makes is pending.
    pub(super) fn convolve_gated(&mut self, w: &DeviceConformer, rows: &Range<usize>) {
        let w = &w.convolution;
        let (model, scratch) = (self.model, *self.scratch);
        let weights = &model.weights;
        let (count, d) = (rows.len(), padded(model.config.n_embd));
        let h = scratch.h.floats(0, tiles(count, d));
        self.normalize_many(Some(&w.norm), rows.clone(), h);
        let gated = weights.matrix(w.gated);
        let (gated_width, width) = (padded(gated.rows), padded(w.channels));
        let doubled = scratch.projections[0].floats(0, tiles(count, gated_width));
        if let Some([[read, _], _]) = w.limits {
            self.limit(read, h, (count, d, Stored::Tiles));
        }
        self.many(gated, h, doubled, count, gated_width);
        if let Some([[_, made], _]) = w.limits {
            self.limit(made, doubled, (count, gated_width, Stored::Products));
        }

        let convolved = scratch.projections[2].floats(0, tiles(count, width));
        self.clear_rest(convolved, w.channels);
        let to = match w.normed {
            Some(_) => scratch.scanned.floats(0, count * width),
            None => convolved,
        };
        let (taps, bias) = (weights.span(w.taps), w.bias.map(|bias| weights.span(bias)));
        let mut constants = [0; CONSTANTS];
        constants[1] = w.count as u32;
        constants[2] = u32::from(bias.is_some()) | if w.normed.is_some() { 4 } else { 2 };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Convolve,
            constants,
            push: Push::new()
                .span(&doubled)
                .span(&taps)
                .span(&bias.unwrap_or(taps))
                .span(&to)
                .u32(w.channels)
                .u32(gated_width)
                .u32(width)
                .u32(count)
                .u32(w.before),
            groups: Groups([w.channels.div_ceil(4 * 128) as u32, count as u32, 1]),
            reads: vec![doubled],
            writes: vec![to],
        });
        if let Some(gains) = w.normed {
            // The activation reads products, which are 16 times smaller than they are.
            let gains = weights.span(gains);
            let eps = model.config.norm_eps;
            let mut constants = [0; CONSTANTS];
            constants[1] = 4 | 32 | 128 | 256;
            self.program.dispatch(Dispatch {
                kernel: Kernel::Norm,
                constants,
                push: Push::new()
                    .span(&to)
                    .span(&to)
                    .span(&to)
                    .span(&convolved)
                    .span(&gains)
                    .span(&gains)
                    .u32(w.channels)
                    .u32(width / 4)
                    .u32(width / 4)
                    .u32(width / 4)
                    .u32(0)
                    .f32(1.0 / 16.0)
                    .f32(eps)
                    .f32(eps),
                groups: Groups([count as u32, 1, 1]),
                reads: vec![to],
                writes: vec![convolved],
            });
            let shape = (count, width, true);
            self.gate(convolved, None, None, convolved, Activation::Silu, shape);
        }
        let out = weights.matrix(w.out);
        let limits = w.limits.map(|[_, [read, made]]| (read, made));
        let parts = self.last_of_many(out, convolved, count, limits);
        self.pending = Some(Pending {
            rows: rows.clone(),
            after: w.after,
            parts,
            scale: None,
        });
    }

    /// The norm at the end of a block, if it has one. What that makes is the rows of the
    /// next one.
    pub(super) fn last_norm(&mut self, w: &DeviceConformer, rows: Range<usize>) {
        if let Some(norm) = &w.last {
            self.normalize_in_place(norm, rows);
        }
    }
}
