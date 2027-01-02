//! The convolutions before the blocks of a Conformer, on a GPU.
//!
//! The rows of such an encoder begin as a spectrogram. Two or three convolutions make
//! smaller pictures of it with many channels, and a map makes a row of each line of the last
//! one. What the first one makes is up to 64 times as large as the spectrogram, so none
//! of it should cross a bus. The matrix units do the products, as in the blocks, and
//! `places.comp` does the rest.
//!
//! A band of lines at a time goes through all of them, so that a long sound takes no more
//! memory for it than a short one. The CPU does it the same way (`media/convolve.rs`).
//!
//! The rows are the first thing that joins the hidden state, which is zero before.

use super::bind::bind_norm;
use super::conformer::padded_rows;
use super::load::{Loaded, Loader};
use super::maps::TILE;
use super::record::{DeviceNorm, Pending, Recorder, activation_code, padded, tiles};
use super::runner::cut;
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Push, Span};
use crate::model::config::Activation;
use crate::model::weights::{Linear, Norm};
use crate::walk::{Step, Walk, for_lines, halvings};

/// Taps of a kernel, 3 by 3.
const TAPS: usize = 9;

/// The most floats that the pictures of a band take. Tests have several bands with little
/// ones.
const BAND_FLOATS: usize = if cfg!(test) { 1 << 14 } else { 1 << 23 };

/// The convolutions before the blocks of an encoder of sounds, and the map after them.
pub(crate) struct FrontWeights<'a> {
    /// The bands of the spectrogram.
    pub bands: usize,
    /// The convolutions.
    pub halvings: Vec<Halving<'a>>,
    /// What follows each of them.
    pub activation: Activation,
    /// Whether the map reads the places of a channel side by side, and not the channels of
    /// a place.
    pub by_channel: bool,
    pub map: &'a Linear,
}

/// A convolution with kernels of 3 by 3 taps. It goes over every other place, and there is a
/// line of zeros around the picture.
pub(crate) struct Halving<'a> {
    /// Taps that each channel has of its own, a row of all channels for each, and their
    /// biases. The map follows then. Otherwise it has the kernels of all channels.
    pub own: Option<(&'a [f32], Option<&'a [f32]>)>,
    pub map: &'a Linear,
    /// LayerNorm over the channels of each place after it, and its epsilon.
    pub norm: Option<(&'a Norm, f32)>,
}

impl FrontWeights<'_> {
    /// Whether the shaders can run it.
    pub fn runs(&self) -> bool {
        let mut channels = 1;
        let fit = self.halvings.iter().all(|w| {
            let reads = match w.own {
                Some((taps, _)) => (channels, taps.len() == TAPS * channels && channels % 4 == 0),
                None => (TAPS * channels, true),
            };
            channels = w.map.rows;
            let normed = w
                .norm
                .as_ref()
                .is_none_or(|(norm, _)| norm.gain.len() == channels);
            // Shaders read and write channels by fours.
            reads == (w.map.matrix.cols, true) && normed && channels % 4 == 0
        });
        let steps = halvings((self.bands, 1), self.halvings.len());
        let places = steps.last().map_or(0, |step| step.walk.out.0);
        fit && places * channels == self.map.matrix.cols
    }
}

/// The same on a device.
pub struct DeviceFront {
    bands: usize,
    halvings: Vec<DeviceHalving>,
    activation: Activation,
    by_channel: bool,
    map: Loaded,
    /// How wide the rows are that the map reads.
    joined: usize,
}

struct DeviceHalving {
    own: Option<(Loaded, Option<Loaded>)>,
    map: Loaded,
    norm: Option<(DeviceNorm, f32)>,
    /// The channels that it reads, and those that it makes.
    channels: (usize, usize),
}

impl DeviceHalving {
    /// How wide the rows are that its map reads.
    fn reads(&self) -> usize {
        match self.own {
            Some(_) => padded(self.channels.0),
            None => padded(TAPS * self.channels.0),
        }
    }
}

impl DeviceFront {
    /// Adds the weights to what is to be loaded.
    pub(super) fn bind(loader: &mut Loader, w: &FrontWeights<'_>) -> DeviceFront {
        let mut channels = 1;
        let halvings = w.halvings.iter().map(|w| {
            let reads = std::mem::replace(&mut channels, w.map.rows);
            let own = w.own.map(|(taps, bias)| {
                let bias = bias.map(|bias| loader.floats(bias));
                (padded_rows(loader, taps, reads), bias)
            });
            DeviceHalving {
                own,
                map: loader.matrix(w.map),
                norm: w.norm.map(|(norm, eps)| (bind_norm(loader, norm), eps)),
                channels: (reads, channels),
            }
        });
        DeviceFront {
            bands: w.bands,
            halvings: halvings.collect(),
            activation: w.activation,
            by_channel: w.by_channel,
            map: loader.matrix(w.map),
            joined: padded(w.map.matrix.cols),
        }
    }

    /// The steps for a spectrogram of so many lines.
    fn steps(&self, lines: usize) -> Vec<Step> {
        halvings((self.bands, lines), self.halvings.len())
    }

    /// The rows that come of a spectrogram of so many floats, and its lines.
    pub fn rows_of(&self, floats: usize) -> (usize, usize) {
        let lines = floats / self.bands;
        let steps = self.steps(lines);
        (steps.last().map_or(lines, |step| step.walk.out.1), lines)
    }

    /// The most floats of a spectrogram that becomes `rows` rows.
    pub fn floats_for(&self, rows: usize) -> usize {
        (rows << self.halvings.len()) * self.bands
    }

    /// How many rows a band of lines becomes in batches of up to `batch` rows, and the
    /// floats that it takes: for what the maps read, and for what they make.
    fn band(&self, batch: usize) -> (usize, [usize; 2]) {
        let sizes = |rows: usize| {
            // What a line needs of the picture before it is a line on either side of two.
            let mut lines = rows;
            let mut most = [0; 2];
            let steps = self.steps(1);
            for (w, step) in self.halvings.iter().zip(&steps).rev() {
                let places = lines * step.walk.out.0;
                let widths = [w.reads(), padded(w.channels.1)];
                for (most, width) in most.iter_mut().zip(widths) {
                    *most = (*most).max(tiles(places, width));
                }
                lines = 2 * lines + 1;
            }
            most
        };
        // Bands begin where a tile does.
        let bands = (1..=batch.div_ceil(TILE)).map(|count| TILE * count);
        let fits = |rows: &usize| sizes(*rows).iter().sum::<usize>() <= BAND_FLOATS;
        let rows = bands.take_while(fits).last().unwrap_or(TILE);
        (rows, sizes(rows))
    }

    /// The floats that it works in, in batches of up to `batch` rows.
    pub fn scratch_floats(&self, batch: usize) -> usize {
        let (_, [reads, makes]) = self.band(batch);
        reads + makes + tiles(batch, self.joined)
    }

    /// The most floats that it needs for a band, and those for each row besides.
    pub fn widths(&self) -> (usize, usize) {
        let (_, [reads, makes]) = self.band(BAND_FLOATS);
        (reads + makes, self.joined / 2 + self.floats_for(1))
    }
}

/// What `places.comp` is to do.
#[derive(Clone, Copy)]
enum Work {
    /// To gather what the kernels of all channels read.
    Patches,
    /// To convolve each channel with taps of its own.
    Convolved,
    /// To make a row of each line.
    Joined,
    /// To normalize each place.
    Normed,
}

/// A picture that a step reads.
#[derive(Clone, Copy)]
struct Picture {
    span: Span,
    /// Places in a line, and lines.
    sides: (usize, usize),
    channels: usize,
    /// Whether it is lines of floats, and whether its activation is still to come.
    floats: bool,
    waits: bool,
}

impl Recorder<'_> {
    /// Makes the rows of a spectrogram of so many lines, which the CPU has written. They
    /// wait to join the hidden state, which is zero then.
    pub(super) fn front(&mut self, front: &DeviceFront, lines: usize) {
        let (model, scratch) = (self.model, *self.scratch);
        let weights = &model.weights;
        let d = padded(model.config.n_embd);
        let steps = front.steps(lines);
        let count = steps.last().map_or(lines, |step| step.walk.out.1);
        let (band, [reads, makes]) = front.band(scratch.layer_rows);
        let sizes = [reads, makes, tiles(count, front.joined)];
        let [read, made, joined] = cut(&scratch.front, sizes);
        for first in (0..count).step_by(band) {
            let parts = for_lines(&steps, first..(first + band).min(count));
            let lines = parts.first().map_or(0..0, |(lines, _)| lines.clone());
            let floats = |lines: usize| lines * front.bands;
            let mut picture = Picture {
                span: scratch
                    .lines
                    .floats(floats(lines.start), floats(lines.len())),
                sides: (front.bands, lines.len()),
                channels: 1,
                floats: true,
                waits: false,
            };
            for (w, (_, walk)) in front.halvings.iter().zip(&parts) {
                let (places, channels) = (walk.out.0 * walk.out.1, w.channels.1);
                let x = read.floats(0, tiles(places, w.reads()));
                let (work, own) = match w.own {
                    Some((taps, bias)) => {
                        let bias = bias.map(|bias| weights.span(bias));
                        (Work::Convolved, Some((weights.span(taps), bias)))
                    }
                    None => (Work::Patches, None),
                };
                self.places(front, work, &picture, walk, own, (x, w.reads()));
                let y = made.floats(0, tiles(places, padded(channels)));
                self.many(weights.matrix(w.map), x, y, places, padded(channels));
                picture = Picture {
                    span: y,
                    sides: walk.out,
                    channels,
                    floats: false,
                    waits: true,
                };
                if let Some((norm, eps)) = &w.norm {
                    self.norm_places(front, &picture, norm, *eps);
                    picture.waits = false;
                }
            }
            // Bands are whole tiles of rows.
            let place = first * front.joined / 2;
            let rows = joined.floats(place, joined.bytes as usize / 4 - place);
            let walk = Walk {
                stride: 1,
                before: (0, 0),
                out: (1, picture.sides.1),
            };
            self.places(
                front,
                Work::Joined,
                &picture,
                &walk,
                None,
                (rows, front.joined),
            );
        }
        let parts = self.many_parts(
            weights.matrix(front.map),
            joined,
            scratch.update,
            count,
            d,
            1,
        );
        self.program.clear(scratch.x.floats(0, count * d));
        self.pending = Some(Pending {
            rows: 0..count,
            after: None,
            parts,
            scale: None,
        });
    }

    /// Makes rows `width` wide of the places of a picture. `own` has the taps and the biases
    /// that each channel has of its own.
    fn places(
        &mut self,
        front: &DeviceFront,
        work: Work,
        picture: &Picture,
        walk: &Walk,
        own: Option<(Span, Option<Span>)>,
        (to, width): (Span, usize),
    ) {
        let (activation, _) = activation_code(front.activation);
        let (taps, bias) = own.unwrap_or((to, None));
        let (across, lines) = walk.out;
        // As half floats.
        let to = to.floats(0, (across * lines).next_multiple_of(TILE) * width / 2);
        let mut constants = [0; CONSTANTS];
        constants[..6].copy_from_slice(&[
            GROUP,
            work as u32,
            u32::from(picture.floats)
                | u32::from(picture.waits) << 1
                | u32::from(bias.is_some()) << 2
                | u32::from(front.by_channel) << 3,
            activation,
            3,
            walk.stride as u32,
        ]);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Places,
            constants,
            push: Push::new()
                .span(&picture.span)
                .span(&to)
                .span(&taps)
                .span(&bias.unwrap_or(taps))
                .u32(picture.sides.0)
                .u32(picture.sides.1)
                .u32(walk.before.0)
                .u32(walk.before.1)
                .u32(across)
                .u32(picture.channels)
                .u32(padded(picture.channels))
                .u32(width)
                .f32(0.0),
            groups: Groups([
                (across * width).div_ceil(4 * GROUP as usize) as u32,
                lines as u32,
                1,
            ]),
            reads: vec![picture.span],
            writes: vec![to],
        });
    }

    /// Normalizes the channels of each place of a picture, and applies the activation.
    fn norm_places(&mut self, front: &DeviceFront, picture: &Picture, norm: &DeviceNorm, eps: f32) {
        let weights = &self.model.weights;
        let (activation, _) = activation_code(front.activation);
        let span = |loaded: Option<Loaded>| loaded.map(|loaded| weights.span(loaded));
        let (gain, bias) = (span(norm.gain), span(norm.bias));
        let gain = gain.expect("a norm with gains");
        // Whole subgroups, and no more of them than have something to do.
        let size = (picture.channels / 4).next_multiple_of(self.subgroup as usize);
        let mut constants = [0; CONSTANTS];
        constants[..4].copy_from_slice(&[
            size.min(GROUP as usize) as u32,
            Work::Normed as u32,
            2 | u32::from(bias.is_some()) << 2,
            activation,
        ]);
        let (across, lines) = picture.sides;
        self.program.dispatch(Dispatch {
            kernel: Kernel::Places,
            constants,
            push: Push::new()
                .span(&picture.span)
                .span(&picture.span)
                .span(&gain)
                .span(&bias.unwrap_or(gain))
                .u32(across)
                .u32(lines)
                .u32(0)
                .u32(0)
                .u32(across)
                .u32(picture.channels)
                .u32(padded(picture.channels))
                .u32(padded(picture.channels))
                .f32(eps),
            groups: Groups([across as u32, lines as u32, 1]),
            reads: vec![picture.span],
            writes: vec![picture.span],
        });
    }
}

/// Invocations of a workgroup.
const GROUP: u32 = 128;
