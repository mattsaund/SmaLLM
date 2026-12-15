//! Soprano's synthesizer, a Vocos decoder. The hidden states of Soprano's
//! language model, one for each speech token it writes, become a wave of
//! 2,048 samples a token at 32 kHz.
//!
//! ```text
//! x  = lerp(states)                                  4 (n - 1) + 1 rows
//! x  = layer_norm(conv(x))                           the input map
//! x += gamma * pw2(gelu(pw1(layer_norm(dw(x)))))     ConvNeXt blocks
//! y  = layer_norm(x) * Wout + bias                   a spectrum of each row
//! ```
//!
//! `lerp` puts three rows between each two states, along the line between
//! them, as `F.interpolate(mode="linear", align_corners=True)` does. `conv`
//! maps a row and its neighbors, as many as its kernel has taps: one in
//! Soprano 1.1, whose file holds a matrix. `dw` convolves each channel with
//! its neighbors in time. The head's row holds the logs of the magnitudes
//! of 1,025 bins and then their phases, and the inverse STFT of those
//! spectra, 512 samples apart, is the wave (`audio/istft.rs`).
//!
//! It follows Soprano's own code (`soprano/vocos` in ekwek1/soprano) where
//! llama.cpp's graph departs from it. Soprano's ISTFT sets the first and the
//! last bin of every spectrum to zero before `torch.istft`, which llama.cpp
//! does not. And llama.cpp rounds the rows to 16 bits before a depthwise
//! convolution whose weights are half floats, as Soprano's file has them,
//! where Soprano keeps floats.

use super::super::vit::{self, layer_norm_rows};
use super::super::{Projector, SharedOut, gelu_exact};
use crate::audio::fft::Complex;
use crate::audio::istft::{Istft, Padding};
use crate::error::{Error, Result};
use crate::gguf::TensorInfo;
use crate::model::{Linear, Matrix, Norm};

/// The rows that each state becomes, and the samples between spectra:
/// `SopranoDecoder`'s defaults, which llama.cpp keeps too. A token is four
/// rows of 512 samples.
const UPSCALE: usize = 4;
const HOP: usize = 512;

/// The samples a second of the wave, as Soprano writes its files.
const RATE: u32 = 32_000;

/// The rows whose neighbors are gathered at once for the input map.
const PIECE: usize = 64;

/// The tensors of the decoder, under `a.gen.wav.`.
const PREFIX: &str = "a.gen.wav";

/// A ConvNeXt block.
struct Block {
    /// The depthwise convolution: each tap's weights for every channel, a
    /// tap after another, and the bias.
    taps: Vec<f32>,
    taps_bias: Vec<f32>,
    norm: Norm,
    up: Linear,
    down: Linear,
    gamma: Vec<f32>,
}

/// Soprano's decoder, bound to the weights of its file.
pub struct Vocos {
    /// The width of the states it reads, the language model's.
    inputs: usize,
    /// The width of its rows.
    width: usize,
    /// The input map, over `input_taps` rows.
    input: Linear,
    input_taps: usize,
    norm: Norm,
    blocks: Vec<Block>,
    output_norm: Norm,
    output: Linear,
    eps: f32,
    istft: Istft,
}

impl Vocos {
    /// Binds the decoder of `projector`, a file whose synthesizer is
    /// `soprano`. The width of the states and of the rows, and the number
    /// of blocks, come from its settings. The size of the transform comes
    /// from the head: two values a bin.
    pub fn bind(projector: &Projector) -> Result<Vocos> {
        let settings = projector
            .synth()
            .ok_or_else(|| Error::invalid("this file has no synthesizer"))?;
        let (inputs, width, n_ff) = (settings.output, settings.width, settings.n_ff);
        let layers = settings.layers;
        if [inputs, width, n_ff, layers].contains(&0) {
            return Err(Error::format(
                "Soprano's decoder lacks a width, its network's or its number of blocks",
            ));
        }
        let name = |part: &str| format!("{PREFIX}.{part}");
        let file = projector.gguf();
        let tensor = |name: &str| {
            file.tensor(name)
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        // A kernel of one tap is a matrix, as llama.cpp's converter writes
        // Soprano 1.1's. Others keep their taps.
        let input_info = tensor(&name("input.weight"))?;
        let (input_taps, matrix) = match input_info.dims[..] {
            [_, _] => (1, true),
            [taps, ..] => (taps, false),
            _ => (0, false),
        };
        if input_taps % 2 == 0 {
            return Err(Error::format("Soprano's input map has an even kernel"));
        }
        let input = match matrix {
            true => projector.linear(&name("input"), width, inputs)?,
            false => convolution(projector, &name("input"), input_taps, inputs, width)?,
        };
        let head = tensor(&name("output.weight"))?.rows();
        let n_fft = head.saturating_sub(2);
        if head % 2 != 0 || n_fft < HOP || n_fft % 2 != 0 {
            return Err(Error::format(format!(
                "Soprano's head makes {head} values a row, no spectrum of frames {HOP} apart"
            )));
        }
        let block = |index: usize| -> Result<Block> {
            let part = |part: &str| name(&format!("up.blk.{index}.{part}"));
            let dw = tensor(&part("dwconv.weight"))?;
            let taps = dw.dims.first().copied().unwrap_or(0);
            if taps % 2 == 0 || dw.n_elements() != taps * width {
                return Err(Error::format(format!(
                    "{} is no depthwise convolution of {width} channels",
                    part("dwconv.weight")
                )));
            }
            Ok(Block {
                taps: taps_first(
                    &projector.vector(&part("dwconv.weight"), taps * width)?,
                    taps,
                ),
                taps_bias: projector.vector(&part("dwconv.bias"), width)?,
                norm: projector.norm(&part("norm"), width)?,
                up: projector.linear(&part("pw1"), n_ff, width)?,
                down: projector.linear(&part("pw2"), width, n_ff)?,
                gamma: projector.vector(&part("gamma"), width)?,
            })
        };
        Ok(Vocos {
            inputs,
            width,
            input,
            input_taps,
            norm: projector.norm(&name("norm"), width)?,
            blocks: (0..layers).map(block).collect::<Result<_>>()?,
            output_norm: projector.norm(&name("output_norm"), width)?,
            output: projector.linear(&name("output"), head, width)?,
            eps: settings.eps,
            istft: Istft::new(n_fft, HOP),
        })
    }

    /// The width of the states it reads.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// The samples of the wave for each state after the first.
    pub fn samples_per_state(&self) -> usize {
        UPSCALE * HOP
    }

    /// The samples a second of the wave.
    pub fn rate(&self) -> u32 {
        RATE
    }

    /// The wave of `states`, rows of [`inputs`](Self::inputs) floats, at
    /// 32 kHz: 2,048 samples for each state after the first. It takes at
    /// least two.
    pub fn wave(&self, projector: &Projector, states: &[f32]) -> Result<Vec<f32>> {
        let spectra = self.spectra(projector, states)?;
        Ok(self.istft.wave(&spectra, Padding::Center))
    }

    /// The spectrum of each row of the decoder, [`Istft::bins`] values a
    /// row, its first and last bin zero.
    pub fn spectra(&self, projector: &Projector, states: &[f32]) -> Result<Vec<Complex>> {
        let n = states.len() / self.inputs;
        if n < 2 || states.len() % self.inputs != 0 {
            return Err(Error::invalid(format!(
                "Soprano's decoder reads two states or more, each {} wide",
                self.inputs
            )));
        }
        let d = self.width;
        let x = stretch(states, self.inputs);
        let rows = x.len() / self.inputs;
        let mut h = vec![0.0; rows * d];
        match self.input_taps {
            1 => vit::multiply(projector, &x, self.inputs, &mut [(&self.input, &mut h)]),
            taps => self.convolve_input(projector, &x, taps, &mut h),
        }
        let mut normed = vec![0.0; rows * d];
        layer_norm_rows(projector, &h, &self.norm, self.eps, &mut normed);
        let mut x = normed;
        let mut up = vec![0.0; rows * self.blocks.first().map_or(0, |b| b.up.rows)];
        for block in &self.blocks {
            let around = depthwise(projector, &x, d, &block.taps, &block.taps_bias);
            layer_norm_rows(projector, &around, &block.norm, self.eps, &mut h);
            up.resize(rows * block.up.rows, 0.0);
            vit::multiply(projector, &h, d, &mut [(&block.up, &mut up)]);
            gelu(projector, &mut up);
            vit::multiply(projector, &up, block.up.rows, &mut [(&block.down, &mut h)]);
            for (x, h) in x.chunks_exact_mut(d).zip(h.chunks_exact(d)) {
                for ((x, h), gamma) in x.iter_mut().zip(h).zip(&block.gamma) {
                    *x += gamma * h;
                }
            }
        }
        layer_norm_rows(projector, &x, &self.output_norm, self.eps, &mut h);
        let head = self.output.rows;
        let mut frames = vec![0.0; rows * head];
        vit::multiply(projector, &h, d, &mut [(&self.output, &mut frames)]);
        let bins = head / 2;
        let mut spectra = Vec::with_capacity(rows * bins);
        for frame in frames.chunks_exact(head) {
            let (logs, phases) = frame.split_at(bins);
            let first = spectra.len();
            for (log, phase) in logs.iter().zip(phases) {
                // At most 100, as Soprano clips it. A NaN stays one.
                let magnitude = log.exp();
                let magnitude = if magnitude > 100.0 { 100.0 } else { magnitude };
                spectra.push(Complex::new(
                    magnitude * phase.cos(),
                    magnitude * phase.sin(),
                ));
            }
            // Soprano's ISTFT drops the first and the last bin. llama.cpp
            // keeps them.
            spectra[first] = Complex::default();
            spectra[first + bins - 1] = Complex::default();
        }
        Ok(spectra)
    }

    /// The input map of a kernel of `taps` rows over the rows of `x`, with
    /// rows of zeros around them.
    fn convolve_input(&self, projector: &Projector, x: &[f32], taps: usize, out: &mut [f32]) {
        let (width, rows) = (self.inputs, x.len() / self.inputs);
        let cols = taps * width;
        let around = taps / 2;
        let mut gathered = vec![0.0; PIECE.min(rows) * cols];
        for (piece, out) in out.chunks_mut(PIECE * self.width).enumerate() {
            let count = out.len() / self.width;
            let gathered = &mut gathered[..count * cols];
            for (row, gathered) in gathered.chunks_exact_mut(cols).enumerate() {
                for tap in 0..taps {
                    let from = (piece * PIECE + row + tap).checked_sub(around);
                    let values = from
                        .filter(|&from| from < rows)
                        .map(|from| &x[from * width..(from + 1) * width]);
                    // The tensor keeps the taps of a channel together.
                    for (channel, place) in gathered[tap..].iter_mut().step_by(taps).enumerate() {
                        *place = values.map_or(0.0, |values| values[channel]);
                    }
                }
            }
            vit::multiply(projector, gathered, cols, &mut [(&self.input, out)]);
        }
    }
}

/// Binds the convolution `name` of `taps` rows from `from` channels to `to`
/// as the matrix of what is gathered around a row: the taps of each input
/// channel, for each output channel, as the tensor keeps them.
fn convolution(
    projector: &Projector,
    name: &str,
    taps: usize,
    from: usize,
    to: usize,
) -> Result<Linear> {
    let full = format!("{name}.weight");
    let bind = |tensor: &TensorInfo| {
        let (ty, cols) = (tensor.ty?, taps.checked_mul(from)?);
        if tensor.dims != [taps, from, to] {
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
    let file = projector.gguf();
    let wrong = || Error::format(format!("tensor {full} is not a convolution of {taps} rows"));
    Ok(Linear {
        matrix: file.tensor(&full).and_then(bind).ok_or_else(wrong)?,
        first_row: 0,
        rows: to,
        bias: Some(projector.vector(&format!("{name}.bias"), to)?),
    })
}

/// A depthwise kernel, as the file keeps it, a channel's taps after
/// another, made a tap's weights for every channel after another.
fn taps_first(stored: &[f32], taps: usize) -> Vec<f32> {
    let channels = stored.len() / taps;
    let mut kernel = vec![0.0; stored.len()];
    for channel in 0..channels {
        for tap in 0..taps {
            kernel[tap * channels + channel] = stored[channel * taps + tap];
        }
    }
    kernel
}

/// The states with `UPSCALE - 1` rows between each two, on the line from
/// one to the next: `F.interpolate` of `UPSCALE * (n - 1) + 1` rows with
/// corners aligned. Each row is `(1 - f) * a + f * b`, as PyTorch computes
/// it in floats.
fn stretch(states: &[f32], width: usize) -> Vec<f32> {
    let n = states.len() / width;
    let rows = UPSCALE * (n - 1) + 1;
    let mut out = vec![0.0; rows * width];
    for (index, row) in out.chunks_exact_mut(width).enumerate() {
        let (at, part) = (index / UPSCALE, index % UPSCALE);
        let a = &states[at * width..(at + 1) * width];
        if part == 0 {
            row.copy_from_slice(a);
            continue;
        }
        let b = &states[(at + 1) * width..(at + 2) * width];
        let f = part as f32 / UPSCALE as f32;
        for ((out, a), b) in row.iter_mut().zip(a).zip(b) {
            *out = (1.0 - f) * a + f * b;
        }
    }
    out
}

/// The depthwise convolution of the rows of `x`, `width` wide: each channel
/// of a row, plus the bias, from that channel of the rows around it,
/// `taps / 2` on each side, with zeros past the ends.
fn depthwise(
    projector: &Projector,
    x: &[f32],
    width: usize,
    taps: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let rows = x.len() / width;
    let count = taps.len() / width;
    let around = count / 2;
    let mut out = vec![0.0; x.len()];
    let shared = SharedOut(out.as_mut_ptr());
    projector.pool().ranges(rows, 16, &|range| {
        for row in range {
            // SAFETY: each row is written by one thread, inside `out`.
            let out = unsafe { shared.slice(row * width, width) };
            out.copy_from_slice(bias);
            for tap in 0..count {
                let Some(from) = (row + tap).checked_sub(around).filter(|&from| from < rows) else {
                    continue;
                };
                let values = &x[from * width..(from + 1) * width];
                let weights = &taps[tap * width..(tap + 1) * width];
                for ((out, value), weight) in out.iter_mut().zip(values).zip(weights) {
                    *out += weight * value;
                }
            }
        }
    });
    out
}

/// GELU in its exact form, as PyTorch's `nn.GELU()` has it, on every value,
/// on the projector's threads.
fn gelu(projector: &Projector, x: &mut [f32]) {
    let len = x.len();
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(len, 16 * 1024, &|range| {
        // SAFETY: the ranges are disjoint and lie inside `x`.
        let values = unsafe { shared.slice(range.start, range.len()) };
        values
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::tensor::TensorType;
    use crate::tensor::f16::f32_to_f16;
    use crate::testing::Rng;

    const INPUTS: usize = 6;
    const WIDTH: usize = 8;
    const FF: usize = 12;
    const BLOCKS: usize = 2;
    /// The head of Soprano's transform: 1,025 bins of 2,048 points.
    const HEAD: usize = 2050;

    /// A tiny decoder whose input map has `taps` taps, with weights of its
    /// own. The maps of the blocks are stored as half floats, as Soprano's
    /// are. A few bins of the head are loud enough to be clipped.
    fn build(taps: usize) -> Vec<u8> {
        let mut rng = Rng(23);
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "soprano");
        for (key, value) in [
            ("projection_dim", INPUTS),
            ("embedding_length", WIDTH),
            ("feed_forward_length", FF),
            ("block_count", BLOCKS),
            ("attention.head_count", 1),
        ] {
            file.u32(&format!("clip.gen.audio.{key}"), value as u32);
        }
        file.f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6);
        let mut floats = |name: &str, dims: &[u64], middle: f32, spread: f32| {
            let count = dims.iter().product::<u64>() as usize;
            let values = rng.floats(count, middle - spread, middle + spread);
            file.tensor_f32(&format!("{PREFIX}.{name}"), dims, &values);
        };
        match taps {
            1 => floats("input.weight", &[INPUTS as u64, WIDTH as u64], 0.0, 0.5),
            _ => floats(
                "input.weight",
                &[taps as u64, INPUTS as u64, WIDTH as u64],
                0.0,
                0.4,
            ),
        }
        floats("input.bias", &[WIDTH as u64], 0.0, 0.2);
        for norm in ["norm", "output_norm"] {
            floats(&format!("{norm}.weight"), &[WIDTH as u64], 1.0, 0.3);
            floats(&format!("{norm}.bias"), &[WIDTH as u64], 0.0, 0.2);
        }
        for block in 0..BLOCKS {
            let name = |part: &str| format!("up.blk.{block}.{part}");
            floats(&name("dwconv.bias"), &[WIDTH as u64], 0.0, 0.2);
            floats(&name("norm.weight"), &[WIDTH as u64], 1.0, 0.3);
            floats(&name("norm.bias"), &[WIDTH as u64], 0.0, 0.2);
            floats(&name("pw1.bias"), &[FF as u64], 0.0, 0.2);
            floats(&name("pw2.bias"), &[WIDTH as u64], 0.0, 0.2);
            floats(&name("gamma"), &[WIDTH as u64], 0.3, 0.2);
        }
        floats("output.weight", &[WIDTH as u64, HEAD as u64], 0.0, 0.5);
        let mut bias = rng.floats(HEAD, -1.0, 1.0);
        bias[3] = 6.0;
        bias[700] = 5.5;
        file.tensor_f32(&format!("{PREFIX}.output.bias"), &[HEAD as u64], &bias);
        let mut halves = |name: &str, dims: &[u64]| {
            let count = dims.iter().product::<u64>() as usize;
            let bytes: Vec<u8> = rng
                .floats(count, -0.5, 0.5)
                .into_iter()
                .flat_map(|value| f32_to_f16(value).to_le_bytes())
                .collect();
            let name = format!("{PREFIX}.{name}");
            file.tensor(&name, dims, TensorType::F16 as u32, bytes);
        };
        for block in 0..BLOCKS {
            let name = |part: &str| format!("up.blk.{block}.{part}");
            halves(&name("dwconv.weight"), &[3, 1, WIDTH as u64]);
            halves(&name("pw1.weight"), &[WIDTH as u64, FF as u64]);
            halves(&name("pw2.weight"), &[FF as u64, WIDTH as u64]);
        }
        file.build()
    }

    fn open(bytes: Vec<u8>) -> Projector {
        Projector::from_gguf(Gguf::from_bytes(bytes).unwrap(), 3).unwrap()
    }

    /// The tensor `name` of the decoder, as doubles.
    fn tensor(file: &Gguf, name: &str) -> Vec<f64> {
        let info = file.tensor(&format!("{PREFIX}.{name}")).unwrap();
        let bytes = file.tensor_data(info);
        match info.ty {
            Some(TensorType::F16) => bytes
                .chunks_exact(2)
                .map(|b| {
                    f64::from(crate::tensor::f16::f16_to_f32(u16::from_le_bytes([
                        b[0], b[1],
                    ])))
                })
                .collect(),
            _ => bytes
                .chunks_exact(4)
                .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
                .collect(),
        }
    }

    /// LayerNorm in doubles, with the gains and biases of `name`.
    fn layer_norm(file: &Gguf, name: &str, x: &[f64]) -> Vec<f64> {
        let (gain, bias) = (
            tensor(file, &format!("{name}.weight")),
            tensor(file, &format!("{name}.bias")),
        );
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let scale = 1.0 / (variance + 1e-6).sqrt();
        x.iter()
            .zip(gain.iter().zip(&bias))
            .map(|(v, (g, b))| (v - mean) * scale * g + b)
            .collect()
    }

    /// A linear map `name` of `rows` outputs on `x`, with its bias.
    fn linear(file: &Gguf, name: &str, rows: usize, x: &[f64]) -> Vec<f64> {
        let weights = tensor(file, &format!("{name}.weight"));
        let bias = tensor(file, &format!("{name}.bias"));
        (0..rows)
            .map(|row| {
                let weights = &weights[row * x.len()..(row + 1) * x.len()];
                bias[row] + weights.iter().zip(x).map(|(w, x)| w * x).sum::<f64>()
            })
            .collect()
    }

    /// GELU through the series of the error function, which converges for
    /// the small values of these tests.
    fn gelu(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let (mut term, mut sum) = (z, z);
        for n in 1..200 {
            term *= -z * z / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        0.5 * x * (1.0 + sum * 2.0 / std::f64::consts::PI.sqrt())
    }

    /// Soprano's decoder in doubles, from its definition: the spectra of
    /// the rows of `states`.
    fn plain(file: &Gguf, states: &[f64], taps: usize) -> Vec<(f64, f64)> {
        let n = states.len() / INPUTS;
        let rows = UPSCALE * (n - 1) + 1;
        let state = |i: usize| &states[i * INPUTS..(i + 1) * INPUTS];
        let stretched: Vec<Vec<f64>> = (0..rows)
            .map(|row| {
                let (at, f) = (row / UPSCALE, (row % UPSCALE) as f64 / UPSCALE as f64);
                let next = state((at + 1).min(n - 1));
                state(at)
                    .iter()
                    .zip(next)
                    .map(|(a, b)| a + f * (b - a))
                    .collect()
            })
            .collect();
        // The input map: for each output, every input channel's taps.
        let weights = tensor(file, "input.weight");
        let bias = tensor(file, "input.bias");
        let mut x: Vec<Vec<f64>> = (0..rows)
            .map(|row| {
                let value = |to: usize| {
                    let mut sum = bias[to];
                    for from in 0..INPUTS {
                        for tap in 0..taps {
                            let at = (row + tap).checked_sub(taps / 2).filter(|&at| at < rows);
                            if let Some(at) = at {
                                sum += weights[(to * INPUTS + from) * taps + tap]
                                    * stretched[at][from];
                            }
                        }
                    }
                    sum
                };
                layer_norm(file, "norm", &(0..WIDTH).map(value).collect::<Vec<_>>())
            })
            .collect();
        for block in 0..BLOCKS {
            let name = |part: &str| format!("up.blk.{block}.{part}");
            let kernel = tensor(file, &name("dwconv.weight"));
            let kernel_bias = tensor(file, &name("dwconv.bias"));
            let gamma = tensor(file, &name("gamma"));
            let around: Vec<Vec<f64>> = (0..rows)
                .map(|row| {
                    (0..WIDTH)
                        .map(|c| {
                            let mut sum = kernel_bias[c];
                            for tap in 0..3 {
                                if let Some(at) = (row + tap).checked_sub(1).filter(|&at| at < rows)
                                {
                                    sum += kernel[c * 3 + tap] * x[at][c];
                                }
                            }
                            sum
                        })
                        .collect()
                })
                .collect();
            for (x, around) in x.iter_mut().zip(&around) {
                let normed = layer_norm(file, &name("norm"), around);
                let up: Vec<f64> = linear(file, &name("pw1"), FF, &normed)
                    .into_iter()
                    .map(gelu)
                    .collect();
                let down = linear(file, &name("pw2"), WIDTH, &up);
                for ((x, d), g) in x.iter_mut().zip(&down).zip(&gamma) {
                    *x += g * d;
                }
            }
        }
        let mut spectra = Vec::new();
        for x in &x {
            let head = linear(file, "output", HEAD, &layer_norm(file, "output_norm", x));
            let bins = HEAD / 2;
            for bin in 0..bins {
                let magnitude = head[bin].exp().min(100.0);
                let phase = head[bins + bin];
                let edge = bin == 0 || bin == bins - 1;
                spectra.push(match edge {
                    true => (0.0, 0.0),
                    false => (magnitude * phase.cos(), magnitude * phase.sin()),
                });
            }
        }
        spectra
    }

    #[test]
    fn spectra_follow_the_definition() {
        let mut rng = Rng(5);
        for taps in [1, 3] {
            let bytes = build(taps);
            let projector = open(bytes.clone());
            let file = Gguf::from_bytes(bytes).unwrap();
            let vocos = Vocos::bind(&projector).unwrap();
            assert_eq!(vocos.inputs(), INPUTS);
            for n in [2, 5, 40] {
                let states = rng.floats(n * INPUTS, -1.5, 1.5);
                let got = vocos.spectra(&projector, &states).unwrap();
                let doubles: Vec<f64> = states.iter().map(|&v| f64::from(v)).collect();
                let want = plain(&file, &doubles, taps);
                assert_eq!(got.len(), want.len());
                let scale = want
                    .iter()
                    .fold(1e-9f64, |max, (re, im)| max.max(re.abs()).max(im.abs()));
                for (index, (got, want)) in got.iter().zip(&want).enumerate() {
                    let error = (f64::from(got.re) - want.0)
                        .abs()
                        .max((f64::from(got.im) - want.1).abs());
                    assert!(
                        error / scale < 1e-4,
                        "{taps} taps, {n} states, value {index}: {got:?} for {want:?}"
                    );
                }
                // Clipped bins are as loud as allowed and no louder.
                let loudest = got.iter().map(|c| c.norm().sqrt()).fold(0.0f32, f32::max);
                assert!(loudest <= 100.0 + 1e-3 && loudest > 99.0, "{loudest}");
                let wave = vocos.wave(&projector, &states).unwrap();
                assert_eq!(wave.len(), (n - 1) * vocos.samples_per_state());
            }
        }
    }

    #[test]
    fn what_cannot_be_run_is_refused() {
        let projector = open(build(1));
        let vocos = Vocos::bind(&projector).unwrap();
        // One state, or rows of another width.
        assert!(vocos.spectra(&projector, &[0.5; INPUTS]).is_err());
        assert!(vocos.spectra(&projector, &[0.5; 2 * INPUTS + 1]).is_err());
        assert!(vocos.spectra(&projector, &[]).is_err());
        // A file without its head, with an even kernel, or without a
        // width. Its width is `width`, and `tensors` adds what it has.
        let refused = |what: &str, width: u32, tensors: &dyn Fn(&mut Builder)| {
            let mut builder = Builder::new();
            builder.string("general.architecture", "clip");
            builder.bool("clip.has_gen_audio_encoder", true);
            builder.string("clip.gen.audio.projector_type", "soprano");
            for (key, value) in [
                ("projection_dim", INPUTS as u32),
                ("embedding_length", width),
                ("feed_forward_length", FF as u32),
                ("block_count", BLOCKS as u32),
            ] {
                builder.u32(&format!("clip.gen.audio.{key}"), value);
            }
            tensors(&mut builder);
            let file = Gguf::from_bytes(builder.build()).unwrap();
            let projector = Projector::from_gguf(file, 1).unwrap();
            let error = Vocos::bind(&projector).err().expect("refused");
            assert!(matches!(error, Error::Format(_)), "{what}: {error}");
            error.to_string()
        };
        let error = refused("no tensors", WIDTH as u32, &|_| {});
        assert!(error.contains("missing tensor"), "{error}");
        let error = refused("an even kernel", WIDTH as u32, &|builder| {
            let dims = [2, INPUTS as u64, WIDTH as u64];
            let name = format!("{PREFIX}.input.weight");
            builder.tensor_f32(&name, &dims, &[0.0; 2 * INPUTS * WIDTH]);
        });
        assert!(error.contains("even kernel"), "{error}");
        let error = refused("no width", 0, &|_| {});
        assert!(error.contains("lacks a width"), "{error}");
    }
}
