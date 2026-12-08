//! WavTokenizer's decoder, a vocoder: codes of sound in, and a spectrogram
//! frame for each of them out. [`Vocoder::wave`] makes a wave of the frames
//! with inverse Fourier transforms.
//!
//! It has no vocabulary, no cache and no positions, so it is no
//! [`Model`](super::Model). Every row of `x` is a code:
//!
//! ```text
//! x  = conv7(embedding)
//! x += conv3(swish(norm(conv3(swish(norm(x))))))      blocks 0, 1, 3 and 4
//! x += out(attention(norm(x)))                        block 2
//! x  = norm(x)                                        block 5
//! x  = layer_norm(x)
//! x += gamma * down(gelu(up(layer_norm(around7(x))))) ConvNeXt blocks
//! y  = layer_norm(x) * Wout + bias
//! ```
//!
//! `norm` is a group norm, over all rows and the channels of a group. `conv7`
//! mixes the channels of seven rows, and `around7` each channel on its own.

use std::f64::consts::PI;
use std::path::Path;

use crate::audio::fft::{Complex, RealFft};
use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::kernels;
use crate::threads::{ThreadPool, default_batch_threads};

use super::adapter::Adapters;
use super::config::Activation;
use super::encoder::{activate, convolve};
use super::forward::read_row;
use super::matmul::{ActScratch, Engine, SharedOutput, Target};
use super::rwkv::layer_norm;
use super::weights::{Linear, Matrix, matrix, taps_first, vector, whole};

/// The architecture, as named in `general.architecture`.
const ARCH: &str = "wavtokenizer-dec";

/// Samples a second in the waves of WavTokenizer, which the file does not
/// say.
const SAMPLE_RATE: u32 = 24_000;

/// Rows whose surroundings are gathered at once for a convolution.
const PIECE: usize = 64;

/// The gain and the bias of a norm.
type Norm = (Vec<f32>, Vec<f32>);

/// A block of the first part.
enum Block {
    /// Two convolutions of three rows, each behind a norm.
    Residual([(Norm, Linear); 2]),
    /// The norm, and the queries, keys, values and output.
    Attention(Norm, [Linear; 4]),
    Norm(Norm),
}

/// A block of the second part.
struct ConvNext {
    around: (Vec<f32>, Vec<f32>),
    norm: Norm,
    up: Linear,
    down: Linear,
    gamma: Vec<f32>,
}

/// A vocoder, with the threads that run it.
pub struct Vocoder {
    file: Gguf,
    embeddings: Matrix,
    first: Linear,
    blocks: Vec<Block>,
    norm: Norm,
    next: Vec<ConvNext>,
    output_norm: Norm,
    output: Linear,
    /// Channels that a group norm takes together.
    group: usize,
    group_eps: f32,
    eps: f32,
    pool: ThreadPool,
    acts: ActScratch,
    adapters: Adapters,
}

impl Vocoder {
    /// Opens the vocoder at `path`, to run on `threads` threads. Zero picks
    /// one per physical core.
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Vocoder> {
        Vocoder::from_gguf(Gguf::open(path)?, threads)
    }

    /// Whether a file holds one.
    pub fn is_in(file: &Gguf) -> bool {
        file.get_str("general.architecture") == Some(ARCH)
    }

    /// Makes one of a parsed file.
    pub fn from_gguf(file: Gguf, threads: usize) -> Result<Vocoder> {
        if !Vocoder::is_in(&file) {
            return Err(Error::invalid("this is not a vocoder"));
        }
        let threads = match threads {
            0 => default_batch_threads(),
            1..=4096 => threads,
            _ => return Err(Error::invalid("thread count out of range")),
        };
        let wrong = |key: &str| Error::format(format!("missing or invalid metadata: {ARCH}.{key}"));
        let count = |key: &str, most: usize| {
            let value = file.get_usize(&format!("{ARCH}.{key}"));
            value
                .filter(|value| (1..=most).contains(value))
                .ok_or_else(|| wrong(key))
        };
        let epsilon = |key: &str| {
            let value = file.get_f32(&format!("{ARCH}.{key}"));
            value.ok_or_else(|| wrong(key))
        };
        let shape = |name: &str| -> Result<&TensorInfo> {
            let tensor = file.tensor(name);
            tensor.ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let table = shape("token_embd.weight")?;
        let (codes, features) = (table.rows(), table.cols());
        let d = shape("token_embd_norm.weight")?.n_elements();
        let n_ff = shape("convnext.0.pw1.weight")?.rows();
        let groups = count("attention.group_norm_groups", 1 << 16)?;

        let norm = |name: &str| -> Result<Norm> {
            Ok((
                vector(&file, &format!("{name}.weight"), d)?,
                vector(&file, &format!("{name}.bias"), d)?,
            ))
        };
        let block = |index: usize| -> Result<Block> {
            let name = |part: &str| format!("posnet.{index}.{part}");
            let half = |number: usize| -> Result<(Norm, Linear)> {
                Ok((
                    norm(&name(&format!("norm{number}")))?,
                    conv(&file, &name(&format!("conv{number}")), 3, d, d)?,
                ))
            };
            let map = |part: &str| conv(&file, &name(part), 1, d, d);
            Ok(match index {
                2 => Block::Attention(
                    norm(&name("attn_norm"))?,
                    [
                        map("attn_q")?,
                        map("attn_k")?,
                        map("attn_v")?,
                        map("attn_output")?,
                    ],
                ),
                5 => Block::Norm(norm(&name("attn_norm"))?),
                _ => Block::Residual([half(1)?, half(2)?]),
            })
        };
        let next = |index: usize| -> Result<ConvNext> {
            let name = |part: &str| format!("convnext.{index}.{part}");
            Ok(ConvNext {
                around: (
                    taps_first(&file, &name("dw.weight"), 7, d)?,
                    vector(&file, &name("dw.bias"), d)?,
                ),
                norm: norm(&name("norm"))?,
                up: whole(&file, &name("pw1"), n_ff, d)?,
                down: whole(&file, &name("pw2"), d, n_ff)?,
                gamma: vector(&file, &name("gamma.weight"), d)?,
            })
        };
        let blocks = 0..count("posnet.block_count", 6)?;
        let nexts = 0..count("convnext.block_count", 512)?;
        Ok(Vocoder {
            embeddings: matrix(&file, "token_embd.weight", codes, features)?,
            first: conv(&file, "conv1d", 7, features, d)?,
            blocks: blocks.map(block).collect::<Result<_>>()?,
            norm: norm("token_embd_norm")?,
            next: nexts.map(next).collect::<Result<_>>()?,
            output_norm: norm("output_norm")?,
            output: whole(&file, "output", shape("output.weight")?.rows(), d)?,
            group: d.div_ceil(groups),
            group_eps: epsilon("attention.group_norm_epsilon")?,
            eps: epsilon("attention.layer_norm_epsilon")?,
            pool: ThreadPool::new(threads),
            acts: ActScratch::default(),
            adapters: Adapters::default(),
            file,
        })
    }

    /// Floats in a frame.
    pub fn width(&self) -> usize {
        self.output.rows
    }

    /// How many codes there are, 0 to one less than this.
    pub fn codes(&self) -> usize {
        self.embeddings.rows
    }

    /// Samples a second of its [`wave`](Self::wave).
    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    /// Samples of the wave for each code: a quarter of a frame's spectrum.
    pub fn samples_per_code(&self) -> usize {
        self.width().saturating_sub(2) / 4
    }

    /// The frames of `codes`, row after row.
    pub fn frames(&mut self, codes: &[u32]) -> Result<Vec<f32>> {
        if codes.is_empty() {
            return Err(Error::invalid("the input is empty"));
        }
        let known = self.embeddings.rows;
        if let Some(bad) = codes.iter().find(|&&code| code as usize >= known) {
            return Err(Error::invalid(format!(
                "code {bad} is not one of the {known} there are"
            )));
        }
        let mut pass = Pass {
            engine: Engine {
                kernels: kernels::best(),
                pool: &self.pool,
                map: self.file.mapping(),
                adapters: &self.adapters,
            },
            acts: &mut self.acts,
            group: self.group,
            group_eps: self.group_eps,
        };
        let (features, d) = (self.embeddings.cols, self.first.rows);
        let mut x = vec![0.0; codes.len() * features];
        for (row, &code) in x.chunks_exact_mut(features).zip(codes) {
            read_row(pass.engine.map, &self.embeddings, code as usize, row);
        }
        x = pass.conv(&self.first, features, &x);
        for block in &self.blocks {
            let mut h = x.clone();
            match block {
                Block::Residual(halves) => {
                    for (norm, map) in halves {
                        pass.group_norm(norm, &mut h);
                        activate(&pass.engine, Activation::Silu, &mut h);
                        h = pass.conv(map, d, &h);
                    }
                }
                Block::Attention(norm, maps) => {
                    pass.group_norm(norm, &mut h);
                    h = pass.attention(maps, &h);
                }
                Block::Norm(norm) => {
                    pass.group_norm(norm, &mut x);
                    continue;
                }
            }
            add(&mut x, &h);
        }
        let normalize = |x: &mut [f32], norm: &Norm| {
            for row in x.chunks_exact_mut(d) {
                layer_norm(row, &norm.0, &norm.1, self.eps);
            }
        };
        normalize(&mut x, &self.norm);
        for block in &self.next {
            let mut h = x.clone();
            convolve(&pass.engine, &block.around, &mut h);
            normalize(&mut h, &block.norm);
            h = pass.conv(&block.up, d, &h);
            activate(&pass.engine, Activation::Gelu, &mut h);
            h = pass.conv(&block.down, block.up.rows, &h);
            for row in h.chunks_exact_mut(d) {
                row.iter_mut().zip(&block.gamma).for_each(|(x, g)| *x *= g);
            }
            add(&mut x, &h);
        }
        normalize(&mut x, &self.output_norm);
        Ok(pass.conv(&self.output, d, &x))
    }

    /// The wave of `codes`, at the [`sample_rate`](Self::sample_rate):
    /// their [`frames`](Self::frames) made into samples, a quarter of a
    /// frame's spectrum for each code.
    pub fn wave(&mut self, codes: &[u32]) -> Result<Vec<f32>> {
        let width = self.width();
        if width < 6 || (width - 2) % 4 != 0 {
            return Err(Error::unsupported(format!("waves of frames {width} wide")));
        }
        Ok(wave_of(&self.frames(codes)?, width))
    }
}

/// What the last part of WavTokenizer makes of its frames. A frame holds the
/// logs of the magnitudes of a spectrum's `n / 2 + 1` bins and then their
/// phases. The inverse transform of each spectrum is weighed by a Hann
/// window, the windows overlap by three quarters, and their sum is divided
/// by that of the squared windows. What is cut from both ends leaves `n / 4`
/// samples for each frame.
///
/// The inverse transform is llama.cpp's, so that the waves agree with those
/// of its `tts` tool: it counts the first and the last bin twice as much as
/// PyTorch's, which WavTokenizer was trained with, and scales the result by
/// `n / (n + 2)`. Doubling those two bins of PyTorch's transform does both.
/// The two waves differ by less than a quieter sound would.
fn wave_of(frames: &[f32], width: usize) -> Vec<f32> {
    let bins = width / 2;
    let n = 2 * (bins - 1);
    let (hop, count) = (n / 4, frames.len() / width);
    let pad = (n - hop) / 2;
    let fft = RealFft::new(n);
    // A periodic Hann window, computed as llama.cpp does.
    let window: Vec<f32> = (0..n)
        .map(|i| {
            let angle = (2.0 * PI * i as f64 / n as f64) as f32;
            (0.5 * (1.0 - angle.cos() as f64)) as f32
        })
        .collect();
    let scale = n as f32 / (n + 2) as f32;
    let mut sum = vec![0.0; (count - 1) * hop + n];
    let mut envelope = vec![0.0; sum.len()];
    let mut spectrum = vec![Complex::default(); bins];
    let mut signal = vec![0.0; n];
    for (index, frame) in frames.chunks_exact(width).enumerate() {
        let (logs, phases) = frame.split_at(bins);
        for (bin, (log, phase)) in spectrum.iter_mut().zip(logs.iter().zip(phases)) {
            // At most 100, as in WavTokenizer. A NaN stays one.
            let magnitude = log.exp();
            let magnitude = if magnitude > 100.0 { 100.0 } else { magnitude };
            *bin = Complex::new(magnitude * phase.cos(), magnitude * phase.sin());
        }
        spectrum[0].re *= 2.0;
        spectrum[bins - 1].re *= 2.0;
        fft.inverse(&spectrum, &mut signal);
        let at = index * hop;
        for ((value, w), (out, envelope)) in signal
            .iter()
            .zip(&window)
            .zip(sum[at..at + n].iter_mut().zip(&mut envelope[at..at + n]))
        {
            *out += value * scale * w;
            *envelope += w * w;
        }
    }
    let kept = pad..sum.len() - pad;
    sum[kept.clone()]
        .iter()
        .zip(&envelope[kept])
        .map(|(value, envelope)| value / envelope)
        .collect()
}

/// `x += other`.
fn add(x: &mut [f32], other: &[f32]) {
    x.iter_mut().zip(other).for_each(|(a, b)| *a += b);
}

/// Binds a convolution of `taps` rows. Its tensor has the taps of every input
/// channel, for each output channel, so it is a matrix of what is gathered.
fn conv(file: &Gguf, name: &str, taps: usize, from: usize, to: usize) -> Result<Linear> {
    let full = format!("{name}.weight");
    let bind = |tensor: &TensorInfo| {
        let (ty, cols) = (tensor.ty?, taps.checked_mul(from)?);
        if tensor.dims != [taps, from, to] || tensor.n_elements() == 0 {
            return None;
        }
        Some(Matrix {
            ty,
            rows: to,
            cols,
            offset: tensor.offset,
            row_bytes: ty.row_bytes(cols)?,
        })
    };
    let wrong = || Error::format(format!("tensor {full} is not a convolution of {taps} rows"));
    Ok(Linear {
        matrix: file.tensor(&full).and_then(bind).ok_or_else(wrong)?,
        first_row: 0,
        rows: to,
        bias: Some(vector(file, &format!("{name}.bias"), to)?),
    })
}

/// One run of the vocoder.
struct Pass<'a> {
    engine: Engine<'a>,
    acts: &'a mut ActScratch,
    group: usize,
    group_eps: f32,
}

impl Pass<'_> {
    /// A convolution of the rows of `x`, which are `width` wide, over as many
    /// rows on both sides as its matrix has taps for. Past the ends there are
    /// zeros. A matrix without taps multiplies the rows.
    fn conv(&mut self, map: &Linear, width: usize, x: &[f32]) -> Vec<f32> {
        let (n, cols) = (x.len() / width, map.matrix.cols);
        let (taps, around) = (cols / width, cols / width / 2);
        let mut out = vec![0.0; n * map.rows];
        if taps == 1 {
            let mut targets = [Target::new(map, &mut out)];
            self.engine.multiply(self.acts, x, width, &mut targets);
            return out;
        }
        let mut gathered = vec![0.0; PIECE.min(n) * cols];
        for (piece, out) in out.chunks_mut(PIECE * map.rows).enumerate() {
            let rows = out.len() / map.rows;
            let gathered = &mut gathered[..rows * cols];
            gathered.fill(0.0);
            for (row, gathered) in gathered.chunks_exact_mut(cols).enumerate() {
                for tap in 0..taps {
                    let from = (piece * PIECE + row + tap).checked_sub(around);
                    let Some(from) = from.filter(|&from| from < n) else {
                        continue;
                    };
                    let values = &x[from * width..(from + 1) * width];
                    for (place, value) in gathered[tap..].iter_mut().step_by(taps).zip(values) {
                        *place = *value;
                    }
                }
            }
            let mut targets = [Target::new(map, out)];
            let engine = &self.engine;
            engine.multiply(self.acts, gathered, cols, &mut targets);
        }
        out
    }

    /// Normalizes the channels of each group over all rows.
    fn group_norm(&self, (gain, bias): &Norm, x: &mut [f32]) {
        let d = gain.len();
        for first in (0..d).step_by(self.group) {
            let channels = first..d.min(first + self.group);
            let count = (x.len() / d * channels.len()) as f64;
            let values = || {
                let rows = x.chunks_exact(d);
                rows.flat_map(|row| &row[channels.clone()])
            };
            let mean = values().map(|&v| v as f64).sum::<f64>() / count;
            let variance = values().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / count;
            let scale = 1.0 / (variance + self.group_eps as f64).sqrt();
            for row in x.chunks_exact_mut(d) {
                for channel in channels.clone() {
                    let unit = ((row[channel] as f64 - mean) * scale) as f32;
                    row[channel] = unit * gain[channel] + bias[channel];
                }
            }
        }
    }

    /// Attention of every row to every row, with one head.
    fn attention(&mut self, [q, k, v, out]: &[Linear; 4], x: &[f32]) -> Vec<f32> {
        let d = q.rows;
        let mut scaled = self.conv(q, d, x);
        let (keys, values) = (self.conv(k, d, x), self.conv(v, d, x));
        let scale = 1.0 / (d as f32).sqrt();
        scaled.iter_mut().for_each(|value| *value *= scale);
        let (n, kernels) = (x.len() / d, self.engine.kernels);
        let mut attended = vec![0.0; n * d];
        let rows = SharedOutput(attended.as_mut_ptr());
        self.engine.pool.ranges(n, 4, &|range| {
            let mut scores = vec![0.0; range.len() * n];
            let queries = &scaled[range.start * d..range.end * d];
            kernels.dot_rows(queries, &keys, d, &mut scores, n);
            for scores in scores.chunks_exact_mut(n) {
                kernels.softmax(scores);
            }
            // SAFETY: the ranges are disjoint and lie inside `attended`.
            let rows = unsafe { rows.slice(range.start * d, range.len() * d) };
            kernels.mix_rows(&scores, &values, d, rows, n);
        });
        self.conv(out, d, &attended)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::super::plain::{self, Plain, add, dot, gelu, relative_error, softmax};
    use super::super::{Model, Vocoder};
    use super::{ARCH, wave_of};
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, random_weights, type_id};

    const CODES: usize = 20;
    const FEATURES: usize = 6;
    const D: usize = 10;
    const FF: usize = 14;
    const WIDTH: usize = 9;

    /// A small vocoder with convolutions of type `ty`. Its ten channels make
    /// three groups of four, the last of which has two.
    fn build(ty: TensorType) -> Vec<u8> {
        build_with(ty, WIDTH)
    }

    /// The same, with frames `width` wide.
    fn build_with(ty: TensorType, width: usize) -> Vec<u8> {
        let mut rng = Rng(17);
        let mut file = Builder::new();
        file.string("general.architecture", ARCH);
        for (key, value) in [
            ("posnet.block_count", 6),
            ("convnext.block_count", 2),
            ("attention.group_norm_groups", 3),
        ] {
            file.u32(&format!("{ARCH}.{key}"), value);
        }
        for key in ["group_norm_epsilon", "layer_norm_epsilon"] {
            file.f32(&format!("{ARCH}.attention.{key}"), 1e-5);
        }
        let mut tensor = |name: &str, dims: &[usize], middle: f32, convolves: bool| {
            let count = dims.iter().product();
            let dims: Vec<u64> = dims.iter().map(|&size| size as u64).collect();
            if convolves {
                let data = random_weights(&mut rng, ty, count, 0.4);
                file.tensor(name, &dims, type_id(ty), data);
            } else {
                let values = rng.floats(count, middle - 0.4, middle + 0.4);
                file.tensor_f32(name, &dims, &values);
            }
        };
        let mut map = |name: &str, dims: &[usize], convolves: bool| {
            let bias = dims[dims.len() - 1];
            tensor(&format!("{name}.weight"), dims, 0.0, convolves);
            tensor(&format!("{name}.bias"), &[bias], 0.0, false);
        };
        map("conv1d", &[7, FEATURES, D], true);
        for block in [0, 1, 3, 4] {
            map(&format!("posnet.{block}.conv1"), &[3, D, D], true);
            map(&format!("posnet.{block}.conv2"), &[3, D, D], true);
        }
        for part in ["q", "k", "v", "output"] {
            map(&format!("posnet.2.attn_{part}"), &[1, D, D], true);
        }
        for block in 0..2 {
            map(&format!("convnext.{block}.dw"), &[7, 1, D], true);
            map(&format!("convnext.{block}.pw1"), &[D, FF], false);
            map(&format!("convnext.{block}.pw2"), &[FF, D], false);
        }
        map("output", &[D, width], false);
        tensor("token_embd.weight", &[FEATURES, CODES], 0.0, false);
        let mut norms = vec!["token_embd_norm".to_string(), "output_norm".to_string()];
        for block in [0, 1, 3, 4] {
            norms.extend([1, 2].map(|half| format!("posnet.{block}.norm{half}")));
        }
        norms.extend([2, 5].map(|block| format!("posnet.{block}.attn_norm")));
        for block in 0..2 {
            norms.push(format!("convnext.{block}.norm"));
            let gamma = format!("convnext.{block}.gamma.weight");
            tensor(&gamma, &[D], 0.5, false);
        }
        for name in norms {
            tensor(&format!("{name}.weight"), &[D], 1.0, false);
            tensor(&format!("{name}.bias"), &[D], 0.0, false);
        }
        file.build()
    }

    type Rows = Vec<Vec<f64>>;

    /// A convolution, channel by channel of the output.
    fn convolved(file: &Plain<'_>, name: &str, x: &Rows) -> Rows {
        let kernel = file.tensor(&format!("{name}.weight"));
        let bias = file.tensor(&format!("{name}.bias"));
        let info = file.info(&format!("{name}.weight"));
        let (taps, inputs) = (info.dims[0], info.dims[1]);
        let value = |row: usize, to: usize| {
            // A channel of `dw` reads itself alone.
            let channels = if inputs == 1 { to..to + 1 } else { 0..inputs };
            let mut sum = bias[to];
            for (index, from) in channels.enumerate() {
                for tap in 0..taps {
                    let at = (row + tap).checked_sub(taps / 2);
                    if let Some(other) = at.and_then(|at| x.get(at)) {
                        sum += kernel[(to * inputs + index) * taps + tap] * other[from];
                    }
                }
            }
            sum
        };
        let row = |row: usize| (0..bias.len()).map(|to| value(row, to)).collect();
        (0..x.len()).map(row).collect()
    }

    fn group_norm(file: &Plain<'_>, name: &str, x: &Rows) -> Rows {
        let gain = file.tensor(&format!("{name}.weight"));
        let bias = file.tensor(&format!("{name}.bias"));
        let mut out = x.clone();
        for group in [0..4, 4..8, 8..10] {
            let all: Vec<f64> = x
                .iter()
                .flat_map(|row| row[group.clone()].to_vec())
                .collect();
            let mean = all.iter().sum::<f64>() / all.len() as f64;
            let square = all.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
            let scale = 1.0 / (square / all.len() as f64 + 1e-5).sqrt();
            for row in &mut out {
                for c in group.clone() {
                    row[c] = (row[c] - mean) * scale * gain[c] + bias[c];
                }
            }
        }
        out
    }

    fn add_rows(x: &mut Rows, other: &Rows) {
        x.iter_mut().zip(other).for_each(|(a, b)| add(a, b));
    }

    /// What the vocoder makes of `codes`, computed plainly.
    fn frames(file: &Plain<'_>, codes: &[u32]) -> Vec<f64> {
        let embedded = |&code: &u32| file.row("token_embd.weight", code as usize);
        let mut x = convolved(file, "conv1d", &codes.iter().map(embedded).collect());
        for block in 0..6 {
            let name = |part: &str| format!("posnet.{block}.{part}");
            match block {
                2 => {
                    let h = group_norm(file, &name("attn_norm"), &x);
                    let [q, k, v] =
                        ["attn_q", "attn_k", "attn_v"].map(|part| convolved(file, &name(part), &h));
                    let attended = q.iter().map(|q| {
                        let scores = k.iter().map(|k| dot(q, k) / (D as f64).sqrt());
                        let mut sum = vec![0.0; D];
                        for (share, v) in softmax(&scores.collect::<Vec<_>>()).iter().zip(&v) {
                            sum.iter_mut().zip(v).for_each(|(s, v)| *s += share * v);
                        }
                        sum
                    });
                    let attended = attended.collect();
                    add_rows(&mut x, &convolved(file, &name("attn_output"), &attended));
                }
                5 => x = group_norm(file, &name("attn_norm"), &x),
                _ => {
                    let mut h = x.clone();
                    for half in [1, 2] {
                        h = group_norm(file, &name(&format!("norm{half}")), &h);
                        let values = h.iter_mut().flatten();
                        values.for_each(|v| *v /= 1.0 + (-*v).exp());
                        h = convolved(file, &name(&format!("conv{half}")), &h);
                    }
                    add_rows(&mut x, &h);
                }
            }
        }
        let norm = |name: &str, x: &Rows| -> Rows {
            let one = |row: &Vec<f64>| file.layer_norm(name, row, 1e-5);
            x.iter().map(one).collect()
        };
        x = norm("token_embd_norm", &x);
        for block in 0..2 {
            let name = |part: &str| format!("convnext.{block}.{part}");
            let h = norm(&name("norm"), &convolved(file, &name("dw"), &x));
            let gamma = file.tensor(&name("gamma.weight"));
            for (x, h) in x.iter_mut().zip(&h) {
                let up = file.apply(&name("pw1"), h).into_iter().map(gelu);
                let h = file.apply(&name("pw2"), &up.collect::<Vec<_>>());
                add(
                    x,
                    &h.iter().zip(&gamma).map(|(h, g)| h * g).collect::<Vec<_>>(),
                );
            }
        }
        let x = norm("output_norm", &x);
        x.iter().flat_map(|row| file.apply("output", row)).collect()
    }

    #[test]
    fn frames_match_plain_ones() {
        for ty in [TensorType::F32, TensorType::F16] {
            let bytes = build(ty);
            let file = Gguf::from_bytes(bytes.clone()).unwrap();
            for threads in [1, 3] {
                let parsed = Gguf::from_bytes(bytes.clone()).unwrap();
                let mut vocoder = Vocoder::from_gguf(parsed, threads).unwrap();
                assert_eq!(vocoder.width(), WIDTH);
                // Few rows, more than fit in a piece, and just as many.
                for n in [1, 5, 64, 150] {
                    let codes: Vec<u32> = (0..n).map(|i| (i * 7 + i / 5) % CODES as u32).collect();
                    let got = vocoder.frames(&codes).unwrap();
                    let error = relative_error(&got, &frames(&Plain(&file), &codes));
                    assert!(error < 2e-4, "{ty:?} {n}: {error}");
                }
            }
        }
    }

    /// llama.cpp's `embd_to_audio` in double precision: each frame's inverse
    /// transform as a plain sum over its bins, windowed, and overlapped.
    fn llama_wave(frames: &[f32], width: usize) -> Vec<f64> {
        let (n, bins) = (width - 2, width / 2);
        let (hop, count) = (n / 4, frames.len() / width);
        let pad = (n - hop) / 2;
        let hann = |i: usize| 0.5 * (1.0 - (2.0 * PI * i as f64 / n as f64).cos());
        let mut sum = vec![0.0; (count - 1) * hop + n];
        let mut envelope = vec![0.0; sum.len()];
        for (index, frame) in frames.chunks_exact(width).enumerate() {
            for k in 0..n {
                let mut value = 0.0;
                for m in 0..bins {
                    let magnitude = (frame[m] as f64).exp().min(100.0);
                    let phase = frame[m + bins] as f64;
                    let angle = 2.0 * PI * (k * m) as f64 / n as f64;
                    value += magnitude * (phase + angle).cos();
                }
                sum[index * hop + k] += value / bins as f64 * hann(k);
                envelope[index * hop + k] += hann(k) * hann(k);
            }
        }
        (pad..sum.len() - pad)
            .map(|i| sum[i] / envelope[i])
            .collect()
    }

    #[test]
    fn waves_are_llama_cpps() {
        let mut rng = Rng(5);
        for (width, count) in [(18, 1), (18, 7), (1282, 3)] {
            let mut frames = Vec::new();
            for _ in 0..count {
                // Magnitudes up to and past the limit of 100.
                frames.extend(rng.floats(width / 2, -4.0, 5.0));
                frames.extend(rng.floats(width / 2, -3.2, 3.2));
            }
            let got = wave_of(&frames, width);
            assert_eq!(got.len(), count * (width - 2) / 4);
            let want = llama_wave(&frames, width);
            let error = relative_error(&got, &want);
            assert!(error < 1e-5, "{width} {count}: {error}");
        }
        // The vocoder makes waves of its frames.
        let bytes = build_with(TensorType::F32, 18);
        let mut vocoder = Vocoder::from_gguf(Gguf::from_bytes(bytes).unwrap(), 2).unwrap();
        assert_eq!(vocoder.samples_per_code(), 4);
        let codes = [3, 1, 4, 1, 5];
        let frames = vocoder.frames(&codes).unwrap();
        assert_eq!(vocoder.wave(&codes).unwrap(), wave_of(&frames, 18));
    }

    #[test]
    fn what_cannot_be_run_is_refused() {
        let open = |bytes| Vocoder::from_gguf(Gguf::from_bytes(bytes).unwrap(), 1);
        let mut vocoder = open(build(TensorType::F32)).unwrap();
        assert!(vocoder.frames(&[]).is_err());
        assert!(vocoder.frames(&[CODES as u32]).is_err());
        // Frames nine wide are no spectrum it can make a wave of.
        assert!(vocoder.wave(&[1, 2]).is_err());
        // It is no model, and a model is none.
        let error = Model::from_bytes(build(TensorType::F32)).err().unwrap();
        assert!(error.to_string().contains("vocoder"), "{error}");
        let mut other = Builder::new();
        other.string("general.architecture", "llama");
        assert!(open(other.build()).is_err());
        // Any number or tensor may be wrong.
        plain::damaged_by(&build(TensorType::F32), &|bytes| {
            let file = Gguf::from_bytes(bytes);
            let Ok(Ok(mut vocoder)) = file.map(|file| Vocoder::from_gguf(file, 1)) else {
                return;
            };
            let _ = vocoder.frames(&[1, 0, 2, 0, 0]);
        });
    }
}
