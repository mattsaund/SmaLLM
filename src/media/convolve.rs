//! Convolutions of the encoders: over pictures and spectrograms, whose
//! places lie line by line with their channels side by side, and over rows
//! of time, which are such a line.
//!
//! One over every channel gathers what its kernel reaches from each place
//! into a row, and the rows meet the kernels in the matrix multiply of
//! `gemm.rs`. One with a kernel for each channel adds the places it reaches,
//! each times the weights of its tap, over all the channels at once. The
//! threads share the lines, or the places of a single line.
//!
//! The encoders of sounds begin with several of them. The first makes far more than it
//! reads, 98 MB for 30 seconds of sound in some. So a band of lines at a time goes through
//! all of them ([`for_lines`]).

use std::ops::Range;

use super::Projector;
use super::vision::read_row;
use super::vit::{self, Activation};
use crate::error::{Error, Result};
use crate::model::Linear;

/// Floats of patches that a convolution gathers at once.
const PATCH_FLOATS: usize = 1 << 21;

/// Floats that a thread makes at a time with a kernel for each channel.
const PLACE_FLOATS: usize = 16 * 1024;

/// Floats that the first of several convolutions makes of a band of lines. Tests have several
/// bands with little ones.
pub(crate) const BAND_FLOATS: usize = if cfg!(test) { 1 << 9 } else { 1 << 20 };

/// Rows that the map after those takes at a time, at least. It unpacks its weights each time.
const MAPPED_ROWS: usize = if cfg!(test) { 9 } else { 128 };

/// How a convolution walks: its step, the zeros before the first column and
/// before the first line, and the columns and lines it makes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk {
    pub stride: usize,
    pub before: (usize, usize),
    pub out: (usize, usize),
}

impl Walk {
    /// The walk of PyTorch's `Conv2d` for a kernel of `size` by `size` over
    /// `width` by `height` places with `pad` zeros on every side.
    pub fn padded((width, height): (usize, usize), size: usize, stride: usize, pad: usize) -> Walk {
        let out = |side: usize| (side + 2 * pad - size) / stride + 1;
        Walk {
            stride,
            before: (pad, pad),
            out: (out(width), out(height)),
        }
    }

    /// Over `n` rows of time, a row for each. The first tap reads the row
    /// `before` rows back, and what lies past either end is zeros.
    pub fn over_time(n: usize, before: usize) -> Walk {
        Walk {
            stride: 1,
            before: (before, 0),
            out: (n, 1),
        }
    }
}

/// One of several convolutions, each of which reads what the one before it made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    pub walk: Walk,
    /// The lines of its kernel, and those of the picture that it reads.
    pub taps: usize,
    pub lines: usize,
}

/// What each of `steps` has to do for the lines `made` of what the last one makes: the lines
/// that it reads, and its walk over those alone.
pub(crate) fn for_lines<const N: usize>(
    steps: &[Step; N],
    mut made: Range<usize>,
) -> [(Range<usize>, Walk); N] {
    let mut parts = steps.map(|step| (0..step.lines, step.walk));
    for (part, &Step { walk, taps, lines }) in parts.iter_mut().zip(steps).rev() {
        let (stride, before) = (walk.stride, walk.before.1);
        let first = (made.start * stride).saturating_sub(before);
        let end = ((made.end - 1) * stride + taps).saturating_sub(before);
        let walk = Walk {
            before: (walk.before.0, before + first - made.start * stride),
            out: (walk.out.0, made.len()),
            ..walk
        };
        made = first..end.min(lines);
        *part = (made.clone(), walk);
    }
    parts
}

/// The first `len` floats of `buffer`, which grows where it has fewer. What is in them is left
/// over from before.
pub(crate) fn room(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// A convolution over every channel: the kernel of each output as a row of
/// the matrix, each input channel's square in turn, line by line, with a
/// bias where the file has one.
pub(crate) struct Conv {
    pub kernels: Linear,
    pub size: usize,
    pub inputs: usize,
}

impl Conv {
    /// The convolution `{name}.weight` of the file, `size` by `size`, with
    /// the bias `{name}.bias` where there is one.
    pub fn bind(projector: &Projector, name: &str, size: usize) -> Result<Conv> {
        let weight = format!("{name}.weight");
        // The kernel of a single place may be a matrix.
        let (inputs, outputs) = match projector.shape(&weight)? {
            [across, down, inputs, outputs] if (across, down) == (size, size) => (inputs, outputs),
            [inputs, outputs, 1, 1] if size == 1 => (inputs, outputs),
            _ => (0, 0),
        };
        if inputs == 0 {
            return Err(Error::format(format!(
                "{weight} is not a {size} by {size} kernel"
            )));
        }
        let mut kernels = vit::matrix_of(projector, &weight, outputs)?;
        let bias = format!("{name}.bias");
        if projector.gguf().tensor(&bias).is_some() {
            kernels.bias = Some(projector.vector(&bias, outputs)?);
        }
        Ok(Conv {
            kernels,
            size,
            inputs,
        })
    }

    /// The places it makes of each of the `count` pictures of `width` by
    /// `height` that `x` holds one after another. The patches are gathered a
    /// band of lines at a time, so they stay small.
    pub fn apply(
        &self,
        projector: &Projector,
        x: &[f32],
        count: usize,
        (width, height): (usize, usize),
        walk: Walk,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; count * walk.out.0 * walk.out.1 * self.kernels.rows];
        self.apply_to(projector, x, count, (width, height), walk, &mut out);
        out
    }

    /// [`apply`](Self::apply) into `out`, whatever that holds.
    pub fn apply_to(
        &self,
        projector: &Projector,
        x: &[f32],
        count: usize,
        (width, height): (usize, usize),
        walk: Walk,
        out: &mut [f32],
    ) {
        let (k, inputs, outputs) = (self.size, self.inputs, self.kernels.rows);
        let (out_w, out_h) = walk.out;
        let cols = inputs * k * k;
        let picture = width * height * inputs;
        let lines = count * out_h;
        assert_eq!(out.len(), lines * out_w * outputs);
        let band = (PATCH_FLOATS / (out_w * cols)).clamp(1, lines);
        let mut patches = vec![0.0f32; band * out_w * cols];
        for (index, rows) in out.chunks_mut(band * out_w * outputs).enumerate() {
            let patches = &mut patches[..rows.len() / outputs * cols];
            vit::in_pieces(projector, patches, out_w * cols, &|line, patches| {
                let line = index * band + line;
                let x = &x[line / out_h * picture..][..picture];
                patches.fill(0.0);
                for (ox, patch) in patches.chunks_exact_mut(cols).enumerate() {
                    let reached = walk.reached((ox, line % out_h), (k, k), (width, height));
                    for (tap, place) in reached {
                        // The place's channels, each into its own square.
                        let place = &x[place * inputs..][..inputs];
                        let squares = patch[tap..].iter_mut().step_by(k * k);
                        squares.zip(place).for_each(|(to, &value)| *to = value);
                    }
                }
            });
            vit::multiply(projector, patches, cols, &mut [(&self.kernels, rows)]);
        }
    }
}

impl Walk {
    /// The taps of a kernel of `across` by `down` that fall on places of a
    /// picture of `width` by `height` for the output at `at`, each with its
    /// place, line by line.
    fn reached(
        self,
        at: (usize, usize),
        (across, down): (usize, usize),
        (width, height): (usize, usize),
    ) -> impl Iterator<Item = (usize, usize)> {
        let (left, top) = (at.0 * self.stride, at.1 * self.stride);
        let (pad_x, pad_y) = self.before;
        (0..down)
            .filter(move |ky| (pad_y..height + pad_y).contains(&(top + ky)))
            .flat_map(move |ky| {
                (0..across)
                    .filter(move |kx| (pad_x..width + pad_x).contains(&(left + kx)))
                    .map(move |kx| {
                        let place = (top + ky - pad_y) * width + left + kx - pad_x;
                        (ky * across + kx, place)
                    })
            })
    }
}

/// A convolution with a kernel for each channel, `across` by `down` taps.
pub(crate) struct Depthwise {
    /// A row of every channel's weight for each tap, line by line.
    weights: Vec<f32>,
    across: usize,
    down: usize,
    bias: Option<Vec<f32>>,
}

impl Depthwise {
    /// A kernel whose file keeps the taps of a channel side by side.
    pub fn new(stored: &[f32], across: usize, down: usize, bias: Option<Vec<f32>>) -> Depthwise {
        let taps = across * down;
        let channels = stored.len() / taps.max(1);
        let mut weights = vec![0.0f32; stored.len()];
        for (channel, kernel) in stored.chunks_exact(taps.max(1)).enumerate() {
            for (tap, &weight) in kernel.iter().enumerate() {
                weights[tap * channels + channel] = weight;
            }
        }
        Depthwise {
            weights,
            across,
            down,
            bias,
        }
    }

    /// The kernel `{name}.weight` of `channels` channels, `across` by `down`
    /// taps each, with the bias `{name}.bias` where there is one.
    pub fn bind(
        projector: &Projector,
        name: &str,
        channels: usize,
        (across, down): (usize, usize),
    ) -> Result<Depthwise> {
        let weight = format!("{name}.weight");
        let matrix = vit::matrix_of(projector, &weight, channels)?.matrix;
        let taps = across * down;
        if taps == 0 || matrix.cols != taps {
            return Err(Error::format(format!(
                "{weight} is not {across} by {down} taps a channel"
            )));
        }
        let mut stored = vec![0.0f32; channels * taps];
        for (channel, kernel) in stored.chunks_exact_mut(taps).enumerate() {
            read_row(projector.gguf().mapping(), &matrix, channel, kernel);
        }
        let bias = format!("{name}.bias");
        let bias = match projector.gguf().tensor(&bias) {
            Some(_) => Some(projector.vector(&bias, channels)?),
            None => None,
        };
        Ok(Depthwise::new(&stored, across, down, bias))
    }

    /// The taps from one line of the kernel to the next.
    pub fn across(&self) -> usize {
        self.across
    }

    /// The taps and the biases where each channel is multiplied by `scale` and added `shift`
    /// after it was convolved: a row of every channel's weight for each tap.
    pub fn scaled(&self, scale: &[f32], shift: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let rows = self.weights.chunks_exact(scale.len());
        let taps = rows.flat_map(|row| row.iter().zip(scale).map(|(weight, by)| weight * by));
        let bias = |channel: usize| self.bias.as_ref().map_or(0.0, |bias| bias[channel]);
        let shifts = shift.iter().zip(scale).enumerate();
        let shifts = shifts.map(|(channel, (shift, by))| bias(channel) * by + shift);
        (taps.collect(), shifts.collect())
    }

    /// The places it makes of `x`, `width` by `height` places.
    pub fn apply(
        &self,
        projector: &Projector,
        x: &[f32],
        sides: (usize, usize),
        walk: Walk,
    ) -> Vec<f32> {
        let channels = self.weights.len() / (self.across * self.down);
        let mut out = vec![0.0f32; walk.out.0 * walk.out.1 * channels];
        self.apply_to(projector, x, sides, walk, &mut out);
        out
    }

    /// [`apply`](Self::apply) into `out`, whatever that holds.
    pub fn apply_to(
        &self,
        projector: &Projector,
        x: &[f32],
        (width, height): (usize, usize),
        walk: Walk,
        out: &mut [f32],
    ) {
        let taps = (self.across, self.down);
        let channels = self.weights.len() / (taps.0 * taps.1);
        let (out_w, out_h) = walk.out;
        assert_eq!(out.len(), out_w * out_h * channels);
        let places = (PLACE_FLOATS / channels).max(1);
        vit::in_pieces(projector, out, places * channels, &|piece, out| {
            for (index, out) in out.chunks_exact_mut(channels).enumerate() {
                let index = piece * places + index;
                match &self.bias {
                    Some(bias) => out.copy_from_slice(bias),
                    None => out.fill(0.0),
                }
                let at = (index % out_w, index / out_w);
                for (tap, place) in walk.reached(at, taps, (width, height)) {
                    let weights = &self.weights[tap * channels..][..channels];
                    let place = &x[place * channels..][..channels];
                    for ((out, &weight), &value) in out.iter_mut().zip(weights).zip(place) {
                        *out += weight * value;
                    }
                }
            }
        });
    }
}

/// The convolutions that make a row of every eight frames of a spectrogram,
/// as NeMo's conformers begin: one of 3 by 3 and stride 2, then two pairs of
/// a depthwise one of stride 2 and one of 1 by 1.
pub(crate) struct Subsampling {
    first: Conv,
    pairs: [(Depthwise, Linear); 2],
}

impl Subsampling {
    pub fn bind(projector: &Projector) -> Result<Subsampling> {
        let first = Conv::bind(projector, "a.conv1d.0", 3)?;
        let channels = first.kernels.rows;
        if first.inputs != 1 {
            return Err(Error::format("the first convolution reads more than one"));
        }
        let pair = |index: usize| -> Result<(Depthwise, Linear)> {
            let name = format!("a.conv1d.{index}");
            let depthwise = Depthwise::bind(projector, &name, channels, (3, 3))?;
            let name = format!("a.conv1d.{}", index + 1);
            let map = Conv::bind(projector, &name, 1)?;
            match (map.inputs, map.kernels.rows) == (channels, channels) {
                true => Ok((depthwise, map.kernels)),
                false => Err(Error::format(format!("{name} has another shape"))),
            }
        };
        let pairs = [pair(2)?, pair(5)?];
        Ok(Subsampling { first, pairs })
    }

    /// The channels of the places it makes.
    pub fn channels(&self) -> usize {
        self.first.kernels.rows
    }

    /// The rows that `input` makes of a picture of one channel and of these `sides`, a row of
    /// bands for each frame: one for every eight frames, of all channels of its places. Comes
    /// with their count. `activation` follows the first convolution and each pair.
    pub fn rows(
        &self,
        projector: &Projector,
        x: &[f32],
        sides: (usize, usize),
        activation: Activation,
        input: &Linear,
    ) -> (Vec<f32>, usize) {
        let channels = self.channels();
        let mut reads = sides;
        let steps = [(); 3].map(|()| {
            let walk = Walk::padded(reads, 3, 2, 1);
            let lines = reads.1;
            reads = walk.out;
            Step {
                walk,
                taps: 3,
                lines,
            }
        });
        let (bands, count) = reads;
        let (mut out, wide) = (vec![0.0f32; count * input.rows], bands * channels);
        // Each line that comes out needs four of what the first one makes.
        let line = 4 * steps[0].walk.out.0 * channels;
        let lines = (BAND_FLOATS / line.max(1)).max(1);
        let rows = MAPPED_ROWS.next_multiple_of(lines);
        // What the convolutions make, what goes into their maps, and into the last one.
        let (mut made, mut mixed, mut flat) = (Vec::new(), Vec::new(), Vec::new());
        for (part, out) in out.chunks_mut((rows * input.rows).max(1)).enumerate() {
            let flat = room(&mut flat, out.len() / input.rows * wide);
            for (band, flat) in flat.chunks_mut((lines * wide).max(1)).enumerate() {
                let first = part * rows + band * lines;
                let parts = for_lines(&steps, first..first + flat.len() / wide);
                let (read, walk) = &parts[0];
                let x = &x[read.start * sides.0..read.end * sides.0];
                let mut shape = walk.out;
                let y = room(&mut made, shape.0 * shape.1 * channels);
                self.first
                    .apply_to(projector, x, 1, (sides.0, read.len()), *walk, y);
                vit::activate(projector, activation, y);
                for ((depthwise, map), (_, walk)) in self.pairs.iter().zip(&parts[1..]) {
                    let len = walk.out.0 * walk.out.1 * channels;
                    let mixed = room(&mut mixed, len);
                    let x = &made[..shape.0 * shape.1 * channels];
                    depthwise.apply_to(projector, x, shape, *walk, mixed);
                    shape = walk.out;
                    let y = room(&mut made, len);
                    vit::multiply(projector, mixed, channels, &mut [(map, &mut *y)]);
                    vit::activate(projector, activation, y);
                }
                let place = |t: usize, band: usize| t * bands + band;
                rows_of_bands(projector, &made, bands, channels, place, flat);
            }
            vit::multiply(projector, flat, wide, &mut [(input, out)]);
        }
        (out, count)
    }

    /// The places it makes of a picture of one channel, and their sides,
    /// with `activation` after the first convolution and after each pair.
    #[cfg(test)]
    pub fn apply(
        &self,
        projector: &Projector,
        x: &[f32],
        sides: (usize, usize),
        activation: Activation,
    ) -> (Vec<f32>, (usize, usize)) {
        let walk = Walk::padded(sides, 3, 2, 1);
        let mut x = self.first.apply(projector, x, 1, sides, walk);
        let mut sides = walk.out;
        vit::activate(projector, activation, &mut x);
        for (depthwise, map) in &self.pairs {
            let walk = Walk::padded(sides, 3, 2, 1);
            let y = depthwise.apply(projector, &x, sides, walk);
            sides = walk.out;
            x = vec![0.0f32; y.len()];
            vit::multiply(projector, &y, self.channels(), &mut [(map, &mut x)]);
            vit::activate(projector, activation, &mut x);
        }
        (x, sides)
    }

    /// The columns of zeros that a sound begins after, for
    /// [`apply_after`](Self::apply_after): one for each convolution, of a
    /// picture of `bands` lines.
    pub fn silence(&self, bands: usize) -> [Vec<f32>; 3] {
        let half = bands.div_ceil(2);
        let sizes = [
            bands,
            half * self.channels(),
            half.div_ceil(2) * self.channels(),
        ];
        sizes.map(|size| vec![0.0; size])
    }

    /// What it makes of a stretch of a picture whose columns go on, and the sides of that:
    /// `before` has the column just before it that each convolution reads, and
    /// gets the ones for the next stretch. Every stretch but the last has a
    /// whole number of eight columns.
    pub fn apply_after(
        &self,
        projector: &Projector,
        before: &mut [Vec<f32>; 3],
        x: &[f32],
        sides: (usize, usize),
        activation: Activation,
    ) -> (Vec<f32>, (usize, usize)) {
        let [first, pairs @ ..] = before;
        // One column more to the left, and none past the picture there.
        let wider = |(width, height): (usize, usize)| (width + 1, height);
        let walk = |sides: (usize, usize)| Walk {
            before: (0, 1),
            ..Walk::padded(sides, 3, 2, 1)
        };
        let x = with_column(first, x, sides.0, 1);
        let mut y = self
            .first
            .apply(projector, &x, 1, wider(sides), walk(sides));
        let mut sides = walk(sides).out;
        vit::activate(projector, activation, &mut y);
        for ((depthwise, map), before) in self.pairs.iter().zip(pairs) {
            let x = with_column(before, &y, sides.0, self.channels());
            let mixed = depthwise.apply(projector, &x, wider(sides), walk(sides));
            sides = walk(sides).out;
            y = vec![0.0f32; mixed.len()];
            vit::multiply(projector, &mixed, self.channels(), &mut [(map, &mut y)]);
            vit::activate(projector, activation, &mut y);
        }
        (y, sides)
    }
}

/// The lines of `x`, `width` places of `channels` floats each, with the place
/// that `before` has for each in front, which becomes the line's last.
fn with_column(before: &mut [f32], x: &[f32], width: usize, channels: usize) -> Vec<f32> {
    let line = width * channels;
    let mut out = Vec::with_capacity(x.len() + before.len());
    for (before, x) in before
        .chunks_exact_mut(channels)
        .zip(x.chunks_exact(line.max(1)))
    {
        out.extend_from_slice(before);
        out.extend_from_slice(x);
        before.copy_from_slice(&x[line - channels..]);
    }
    out
}

/// Writes a row for each step of time of the places of `x`, `channels`
/// floats each: the bands of a channel side by side, channel after channel.
/// `place` says where a step and a band are.
pub(crate) fn rows_of_bands(
    projector: &Projector,
    x: &[f32],
    bands: usize,
    channels: usize,
    place: impl Fn(usize, usize) -> usize + Sync,
    out: &mut [f32],
) {
    vit::in_pieces(projector, out, bands * channels, &|t, row| {
        for band in 0..bands {
            let from = &x[place(t, band) * channels..][..channels];
            let to = row[band..].iter_mut().step_by(bands);
            to.zip(from).for_each(|(to, &value)| *to = value);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// A file with a convolution `c` of 3 by 3 from 4 channels to 5, one
    /// with a kernel for each of 6 channels `d`, 3 taps across and 2 down,
    /// and `wide` of 3 by 3 from 128 channels to 2, on three threads.
    fn file() -> (Projector, [Vec<f32>; 5]) {
        let mut rng = Rng(11);
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "chatterbox");
        let sizes: [(&str, &[u64]); 5] = [
            ("c.weight", &[3, 3, 4, 5]),
            ("c.bias", &[5]),
            ("d.weight", &[3, 2, 1, 6]),
            ("d.bias", &[6]),
            ("wide.weight", &[3, 3, 128, 2]),
        ];
        let tensors = sizes.map(|(name, dims)| {
            let count: u64 = dims.iter().product();
            let values = rng.floats(count as usize, -1.0, 1.0);
            builder.tensor_f32(name, dims, &values);
            values
        });
        let file = Gguf::from_bytes(builder.build()).unwrap();
        (Projector::from_gguf(file, 3).unwrap(), tensors)
    }

    /// The place that tap `tap` of the output `out` reads along a side of
    /// `len`, where there is one.
    fn place(out: usize, tap: usize, stride: usize, before: usize, len: usize) -> Option<usize> {
        (out * stride + tap)
            .checked_sub(before)
            .filter(|&at| at < len)
    }

    #[test]
    fn convolutions_match_plain_ones() {
        let (projector, [c, c_bias, d, d_bias, wide]) = file();
        let mut rng = Rng(12);
        let (width, height) = (9, 7);
        let walks = [
            Walk::padded((width, height), 3, 1, 1),
            Walk::padded((width, height), 3, 2, 0),
            // Zeros on the left and none above, as Gemma 3n's sounds.
            Walk {
                stride: 2,
                before: (1, 0),
                out: (5, 4),
            },
        ];
        let conv = Conv::bind(&projector, "c", 3).unwrap();
        assert_eq!((conv.inputs, conv.kernels.rows), (4, 5));
        // Two pictures one after another.
        let x = rng.floats(2 * width * height * 4, -1.0, 1.0);
        for walk in walks {
            let got = conv.apply(&projector, &x, 2, (width, height), walk);
            let (out_w, out_h) = walk.out;
            assert_eq!(got.len(), 2 * out_w * out_h * 5, "{walk:?}");
            for (index, &got) in got.iter().enumerate() {
                let (output, at) = (index % 5, index / 5);
                let (picture, at) = (at / (out_w * out_h), at % (out_w * out_h));
                let mut want = f64::from(c_bias[output]);
                for tap in 0..9 {
                    let line = place(at / out_w, tap / 3, walk.stride, walk.before.1, height);
                    let column = place(at % out_w, tap % 3, walk.stride, walk.before.0, width);
                    let (Some(line), Some(column)) = (line, column) else {
                        continue;
                    };
                    for input in 0..4 {
                        let from = ((picture * height + line) * width + column) * 4 + input;
                        let weight = c[(output * 4 + input) * 9 + tap];
                        want += f64::from(weight) * f64::from(x[from]);
                    }
                }
                assert!((f64::from(got) - want).abs() < 1e-5, "{walk:?} {index}");
            }
        }
        // A kernel for each channel, over a picture and over time.
        let kernel = Depthwise::bind(&projector, "d", 6, (3, 2)).unwrap();
        assert_eq!(kernel.across(), 3);
        let x = rng.floats(width * height * 6, -1.0, 1.0);
        for walk in walks {
            let got = kernel.apply(&projector, &x, (width, height), walk);
            let out_w = walk.out.0;
            assert_eq!(got.len(), out_w * walk.out.1 * 6);
            for (index, &got) in got.iter().enumerate() {
                let (channel, at) = (index % 6, index / 6);
                let mut want = f64::from(d_bias[channel]);
                for tap in 0..6 {
                    let line = place(at / out_w, tap / 3, walk.stride, walk.before.1, height);
                    let column = place(at % out_w, tap % 3, walk.stride, walk.before.0, width);
                    if let (Some(line), Some(column)) = (line, column) {
                        let value = x[(line * width + column) * 6 + channel];
                        want += f64::from(d[channel * 6 + tap]) * f64::from(value);
                    }
                }
                assert!((f64::from(got) - want).abs() < 1e-5, "{walk:?} {index}");
            }
        }
        // More patches than are gathered at once.
        let conv = Conv::bind(&projector, "wide", 3).unwrap();
        let sides = (60, 40);
        let x = rng.floats(sides.0 * sides.1 * 128, -1.0, 1.0);
        assert!(sides.0 * sides.1 * 128 * 9 > PATCH_FLOATS);
        let got = conv.apply(&projector, &x, 1, sides, Walk::padded(sides, 3, 1, 1));
        for (line, column) in [(0, 0), (19, 59), (33, 7), (39, 59)] {
            for output in 0..2 {
                let mut want = 0.0f64;
                for tap in 0..9 {
                    let from = (
                        place(line, tap / 3, 1, 1, sides.1),
                        place(column, tap % 3, 1, 1, sides.0),
                    );
                    if let (Some(y), Some(x_at)) = from {
                        for input in 0..128 {
                            let weight = wide[(output * 128 + input) * 9 + tap];
                            let value = x[(y * sides.0 + x_at) * 128 + input];
                            want += f64::from(weight) * f64::from(value);
                        }
                    }
                }
                let got = f64::from(got[(line * sides.0 + column) * 2 + output]);
                assert!((got - want).abs() < 1e-4, "{line} {column}: {got} {want}");
            }
        }
    }

    #[test]
    fn a_part_of_the_lines_needs_a_part_of_the_picture() {
        let (projector, _) = file();
        let conv = Conv::bind(&projector, "c", 3).unwrap();
        let kernel = Depthwise::bind(&projector, "d", 6, (3, 2)).unwrap();
        let mut rng = Rng(13);
        let (width, height) = (9, 11);
        let x = rng.floats(width * height * 4, -1.0, 1.0);
        let z = rng.floats(width * height * 6, -1.0, 1.0);
        let walks = [
            Walk::padded((width, height), 3, 1, 1),
            Walk::padded((width, height), 3, 2, 1),
            Walk {
                stride: 2,
                before: (1, 0),
                out: (5, 6),
            },
        ];
        let close = |got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len());
            let near = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-5;
            assert!(got.iter().zip(want).all(near));
        };
        for walk in walks {
            let whole = conv.apply(&projector, &x, 1, (width, height), walk);
            let spread = kernel.apply(&projector, &z, (width, height), walk);
            let out_h = walk.out.1;
            for made in (0..out_h).flat_map(|a| (a + 1..=out_h).map(move |b| a..b)) {
                let part = |taps: usize| {
                    let step = Step {
                        walk,
                        taps,
                        lines: height,
                    };
                    let [(read, walk)] = for_lines(&[step], made.clone());
                    assert!(read.len() <= made.len() * walk.stride + taps);
                    (read, walk)
                };
                let lines = |line: usize| made.start * line..made.end * line;
                let (read, walk) = part(3);
                let x = &x[read.start * width * 4..read.end * width * 4];
                let got = conv.apply(&projector, x, 1, (width, read.len()), walk);
                close(&got, &whole[lines(walk.out.0 * 5)]);
                let (read, walk) = part(2);
                let z = &z[read.start * width * 6..read.end * width * 6];
                let got = kernel.apply(&projector, z, (width, read.len()), walk);
                close(&got, &spread[lines(walk.out.0 * 6)]);
            }
        }
    }

    #[test]
    fn a_kernel_over_time_reads_the_rows_around() {
        let (projector, _) = file();
        // Two channels, three taps each.
        let kernel = Depthwise::new(&[1.0, 2.0, 3.0, 10.0, 0.0, -1.0], 3, 1, None);
        let x = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
        let around = kernel.apply(&projector, &x, (4, 1), Walk::over_time(4, 1));
        assert_eq!(around, [8.0, -2.0, 14.0, 7.0, 20.0, 16.0, 11.0, 30.0]);
        let back = kernel.apply(&projector, &x, (4, 1), Walk::over_time(4, 2));
        assert_eq!(back, [3.0, -1.0, 8.0, -2.0, 14.0, 7.0, 20.0, 16.0]);
    }

    #[test]
    fn shapes_that_are_no_kernel_are_refused() {
        let (projector, _) = file();
        assert!(Conv::bind(&projector, "c", 4).is_err());
        assert!(Conv::bind(&projector, "missing", 3).is_err());
        assert!(Depthwise::bind(&projector, "d", 6, (3, 3)).is_err());
        assert!(Subsampling::bind(&projector).is_err());
    }

    #[test]
    fn the_bands_of_a_channel_lie_side_by_side() {
        let (projector, _) = file();
        // Two steps of three bands of two channels: a line for each step.
        let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut rows = [0.0; 12];
        let place = |t: usize, band: usize| t * 3 + band;
        rows_of_bands(&projector, &x, 3, 2, place, &mut rows);
        assert_eq!(
            rows,
            [0.0, 2.0, 4.0, 1.0, 3.0, 5.0, 6.0, 8.0, 10.0, 7.0, 9.0, 11.0]
        );
    }
}
