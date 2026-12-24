//! Kokoro's synthesizer: StyleTTS 2's predictor of durations, pitch and
//! energy, and its iSTFTNet decoder. The states of Kokoro's text model, an
//! ALBERT that read the phonemes, become 24 kHz speech in one go.
//!
//! ```text
//! cnn   = text encoder: embedding, 3 x (conv, layer norm, leaky ReLU)
//! d     = LSTMs over the states and the voice's style: frames per phoneme
//! asr   = LSTM(cnn), each phoneme's row repeated for its frames
//! F0, N = 3 x AdaIN blocks over a shared LSTM: pitch and energy, 2 a frame
//! x     = AdaIN blocks over asr, F0 and N, at twice the frame rate
//! x     = 2 x (upsampling, plus the source's spectra, AdaIN blocks with snakes)
//! wave  = inverse STFT of conv_post(x): 20 points, 5 apart
//! ```
//!
//! The source is a sum of nine harmonics of the pitch, with noise where it
//! is unvoiced, and its spectra join the decoder at each rate. Its noise is
//! drawn from `std::mt19937` with libstdc++'s normal distribution, as
//! llama.cpp draws it (`random.rs`), so a seed makes the same noise.
//!
//! llama.cpp runs this in three graphs with the LSTMs, the alignment, the
//! source and the transform on the host in between (`tools/mtmd/models/
//! kokoro.cpp`). This follows it step by step. Its convolutions round their
//! inputs to 16 bits for the file's half-float kernels, where Kokoro's code
//! and this keep floats.

use super::super::{Projector, SharedOut, vit};
use super::random::{Mt19937, Normal};
use crate::audio::fft::Complex;
use crate::audio::istft::{Istft, Padding};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::model::{self, Linear, Matrix};
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;

/// The width of a style: a voice's row is the decoder's style, then the
/// predictor's.
pub const STYLE: usize = 128;

/// The width of the predictor's LSTMs, both directions together.
const HIDDEN: usize = 512;

/// The harmonics of the source: the pitch and eight overtones.
const HARMONICS: usize = 9;

/// Samples for each step of the pitch: the decoder's upsampling, 10 and 6,
/// times the hop of the transform.
const UPSAMPLE: usize = 300;

/// The transform at the end, and of the source.
const N_FFT: usize = 20;
const HOP: usize = 5;

/// The samples a second.
const RATE: u32 = 24_000;

/// The epsilon of every norm of the synthesizer.
const EPS: f32 = 1e-5;

/// The floats a convolution gathers at a time, 16 MiB.
const GATHERED: usize = 4 << 20;

/// A one-dimensional convolution of the file: its matrix has a row of the
/// taps of each input channel, a channel after another, for each output
/// channel, as the file keeps a kernel of `[taps, inputs, outputs]`.
struct Conv {
    linear: Linear,
    taps: usize,
    inputs: usize,
}

impl Conv {
    /// Binds `{name}.weight` and its bias, where it has one.
    fn bind(projector: &Projector, name: &str) -> Result<Conv> {
        let file = projector.gguf();
        let full = format!("{name}.weight");
        let wrong = || Error::format(format!("{full} is no convolution"));
        let tensor = file.tensor(&full).ok_or_else(wrong)?;
        let Some([taps, inputs, outputs]) = tensor.shape() else {
            return Err(wrong());
        };
        let ty = tensor.ty.ok_or_else(wrong)?;
        let cols = taps.checked_mul(inputs).ok_or_else(wrong)?;
        let row_bytes = ty.row_bytes(cols).ok_or_else(wrong)?;
        Ok(Conv {
            linear: Linear {
                matrix: Matrix {
                    ty,
                    rows: outputs,
                    cols,
                    offset: tensor.offset,
                    row_bytes,
                    scales: None,
                    fold: None,
                },
                first_row: 0,
                rows: outputs,
                bias: model::optional_vector(file, &format!("{name}.bias"), outputs)?,
            },
            taps,
            inputs,
        })
    }

    fn outputs(&self) -> usize {
        self.linear.rows
    }

    /// The convolution of `x`, rows of [`inputs`](Self::inputs) floats one
    /// step of time apart, with zeros past its ends: `taps` rows,
    /// `dilation` apart, from `pad` rows before each multiple of `stride`.
    fn run(
        &self,
        projector: &Projector,
        x: &[f32],
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Vec<f32> {
        let (taps, inputs, outputs) = (self.taps, self.inputs, self.outputs());
        let rows = x.len() / inputs;
        let span = dilation * (taps - 1) + 1;
        let count = match (rows + 2 * pad).checked_sub(span) {
            Some(room) => room / stride + 1,
            None => 0,
        };
        let mut out = vec![0.0; count * outputs];
        if taps == 1 && stride == 1 && pad == 0 {
            vit::multiply(projector, x, inputs, &mut [(&self.linear, &mut out)]);
            return out;
        }
        let cols = taps * inputs;
        let piece = (GATHERED / cols).max(1);
        let mut gathered = vec![0.0; piece.min(count) * cols];
        for (index, out) in out.chunks_mut(piece * outputs).enumerate() {
            let first = index * piece;
            let gathered = &mut gathered[..out.len() / outputs * cols];
            let shared = SharedOut(gathered.as_mut_ptr());
            projector.pool().ranges(out.len() / outputs, 64, &|range| {
                for row in range {
                    // SAFETY: each row is written by one thread, inside
                    // `gathered`.
                    let row_out = unsafe { shared.slice(row * cols, cols) };
                    for tap in 0..taps {
                        let at = ((first + row) * stride + tap * dilation).checked_sub(pad);
                        let from = at.filter(|&at| at < rows);
                        let values = from.map(|at| &x[at * inputs..(at + 1) * inputs]);
                        for (channel, place) in row_out[tap..].iter_mut().step_by(taps).enumerate()
                        {
                            *place = values.map_or(0.0, |values| values[channel]);
                        }
                    }
                }
            });
            vit::multiply(projector, gathered, cols, &mut [(&self.linear, out)]);
        }
        out
    }
}

/// A transposed convolution of the file, the upsampling of the decoder. Its
/// kernel is `[taps, outputs, inputs]` and `taps` is twice the stride, so
/// each output takes two rows of the input. Phase `r` of the outputs takes
/// taps `r` and `r + stride`, so a row of the input with the row before it
/// makes `stride` rows of the output at once: one matrix multiply, whose
/// matrix is the kernel laid out anew, a copy of floats in memory.
struct Transposed {
    map: Mapping,
    linear: Linear,
    stride: usize,
    inputs: usize,
    outputs: usize,
    bias: Vec<f32>,
}

impl Transposed {
    fn bind(projector: &Projector, name: &str) -> Result<Transposed> {
        let file = projector.gguf();
        let full = format!("{name}.weight");
        let wrong = || Error::format(format!("{full} is no upsampling of twice its stride"));
        let tensor = file.tensor(&full).ok_or_else(wrong)?;
        let Some([taps, outputs, inputs]) = tensor.shape() else {
            return Err(wrong());
        };
        if taps < 2 || taps % 2 != 0 {
            return Err(wrong());
        }
        let stride = taps / 2;
        let kernel = model::vector(file, &full, taps * outputs * inputs)?;
        // Row (phase, output), columns (tap of the phase, input): the input
        // row itself, then the row before it.
        let cols = 2 * inputs;
        let mut laid = Vec::with_capacity(stride * outputs * cols * 4);
        for phase in 0..stride {
            for output in 0..outputs {
                for step in 0..2 {
                    let tap = phase + step * stride;
                    for input in 0..inputs {
                        let value = kernel[(input * outputs + output) * taps + tap];
                        laid.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        let rows = stride * outputs;
        Ok(Transposed {
            map: Mapping::from_vec(laid),
            linear: Linear {
                matrix: Matrix {
                    ty: TensorType::F32,
                    rows,
                    cols,
                    offset: 0,
                    row_bytes: cols * 4,
                    scales: None,
                    fold: None,
                },
                first_row: 0,
                rows,
                bias: None,
            },
            stride,
            inputs,
            outputs,
            bias: model::vector(file, &format!("{name}.bias"), outputs)?,
        })
    }

    /// `ConvTranspose1d` of `x` with a padding of half the stride, as the
    /// decoder's has, and its bias: `stride` rows for each row of `x`.
    fn run(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let (inputs, outputs, stride) = (self.inputs, self.outputs, self.stride);
        let rows = x.len() / inputs;
        // Each row of the input with the one before it, one more than there
        // are rows, for the last row's second tap.
        let mut pairs = vec![0.0; (rows + 1) * 2 * inputs];
        for (index, pair) in pairs.chunks_exact_mut(2 * inputs).enumerate() {
            let (now, before) = pair.split_at_mut(inputs);
            if index < rows {
                now.copy_from_slice(&x[index * inputs..(index + 1) * inputs]);
            }
            if index > 0 {
                before.copy_from_slice(&x[(index - 1) * inputs..index * inputs]);
            }
        }
        let mut full = vec![0.0; (rows + 1) * stride * outputs];
        let cols = 2 * inputs;
        let multiply = |x: &[f32], out: &mut [f32]| match x.len() / cols {
            n if n >= 16 => {
                super::super::gemm::multiply(projector, &self.map, x, cols, &self.linear, out)
            }
            _ => projector.multiply_in(&self.map, x, cols, &mut [(&self.linear, out)]),
        };
        multiply(&pairs, &mut full);
        // The padding cuts half a stride from each end.
        let trim = stride / 2;
        let count = (rows + 1) * stride - 2 * trim;
        let mut out = full[trim * outputs..(trim + count) * outputs].to_vec();
        for row in out.chunks_exact_mut(outputs) {
            row.iter_mut().zip(&self.bias).for_each(|(x, b)| *x += b);
        }
        out
    }
}

/// The map of a style to the scales and shifts of an AdaIN's channels: the
/// scales first.
struct AdaIn {
    fc: Linear,
}

impl AdaIn {
    fn bind(projector: &Projector, name: &str, channels: usize) -> Result<AdaIn> {
        Ok(AdaIn {
            fc: projector.linear(&format!("{name}.fc"), 2 * channels, STYLE)?,
        })
    }

    /// `x` normalized over time in each channel, then scaled by one plus
    /// the style's scale and shifted by its shift: `AdaIN1d`.
    fn apply(&self, projector: &Projector, x: &mut [f32], style: &[f32]) {
        let channels = self.fc.rows / 2;
        let mut scales = vec![0.0; 2 * channels];
        vit::multiply(projector, style, STYLE, &mut [(&self.fc, &mut scales)]);
        let (gamma, beta) = scales.split_at(channels);
        instance_norm(projector, x, channels, gamma, beta);
    }
}

/// Each channel of `x`, rows of `channels`, normalized over time as ggml's
/// `ggml_norm` does it: the mean in double precision rounded to a float,
/// the squares of the differences summed in double precision. Then `x +
/// x * gamma + beta`, as llama.cpp's graph adds them.
fn instance_norm(
    projector: &Projector,
    x: &mut [f32],
    channels: usize,
    gamma: &[f32],
    beta: &[f32],
) {
    let rows = x.len() / channels;
    if rows == 0 {
        return;
    }
    let mut mean = vec![0.0f64; channels];
    for row in x.chunks_exact(channels) {
        mean.iter_mut()
            .zip(row)
            .for_each(|(m, v)| *m += f64::from(*v));
    }
    let mean: Vec<f32> = mean.iter().map(|sum| (sum / rows as f64) as f32).collect();
    let mut squares = vec![0.0f64; channels];
    for row in x.chunks_exact(channels) {
        for ((s, v), m) in squares.iter_mut().zip(row).zip(&mean) {
            let d = v - m;
            *s += f64::from(d * d);
        }
    }
    let scale: Vec<f32> = squares
        .iter()
        .map(|sum| 1.0 / ((sum / rows as f64) as f32 + EPS).sqrt())
        .collect();
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(rows, 256, &|range| {
        // SAFETY: the rows of each range are written by one thread.
        let x = unsafe { shared.slice(range.start * channels, range.len() * channels) };
        for row in x.chunks_exact_mut(channels) {
            for c in 0..channels {
                let normed = (row[c] - mean[c]) * scale[c];
                row[c] = normed + normed * gamma[c] + beta[c];
            }
        }
    });
}

/// LeakyReLU, as ggml's: the value where it is positive, `slope` times it
/// where it is negative.
fn leaky(projector: &Projector, x: &mut [f32], slope: f32) {
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(x.len(), 64 * 1024, &|range| {
        // SAFETY: the ranges are disjoint and lie inside `x`.
        let x = unsafe { shared.slice(range.start, range.len()) };
        for v in x {
            *v = if *v > 0.0 { *v } else { 0.0 } + slope * if *v < 0.0 { *v } else { 0.0 };
        }
    });
}

/// The snake of BigVGAN, `x + sin(alpha x)^2 / alpha`, with an alpha for
/// each channel.
fn snake(projector: &Projector, x: &mut [f32], alpha: &[f32]) {
    let channels = alpha.len();
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(x.len() / channels, 256, &|range| {
        // SAFETY: the rows of each range are written by one thread.
        let x = unsafe { shared.slice(range.start * channels, range.len() * channels) };
        for row in x.chunks_exact_mut(channels) {
            for (v, a) in row.iter_mut().zip(alpha) {
                let s = (*v * a).sin();
                *v += s * s / a;
            }
        }
    });
}

/// Rows of `a` and `b`, the same in number, side by side.
fn side_by_side(a: &[f32], a_width: usize, b: &[f32], b_width: usize) -> Vec<f32> {
    let rows = a.len() / a_width.max(1);
    let mut out = Vec::with_capacity(rows * (a_width + b_width));
    for row in 0..rows {
        out.extend_from_slice(&a[row * a_width..(row + 1) * a_width]);
        out.extend_from_slice(&b[row * b_width..(row + 1) * b_width]);
    }
    out
}

/// Each row twice: upsampling to the nearest.
fn twice(x: &[f32], width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(2 * x.len());
    for row in x.chunks_exact(width) {
        out.extend_from_slice(row);
        out.extend_from_slice(row);
    }
    out
}

/// `AdainResBlk1d` of StyleTTS 2: two AdaINs and convolutions of 3 taps,
/// added to the input, mapped where the widths differ, and divided by the
/// root of two. One of them doubles the rate: a depthwise transposed
/// convolution of 3 taps after the first AdaIN, and each row twice in the
/// shortcut.
struct ResBlock {
    norm1: AdaIn,
    conv1: Conv,
    norm2: AdaIn,
    conv2: Conv,
    shortcut: Option<Conv>,
    /// The depthwise kernel, a tap's weights for every channel after
    /// another, and its bias.
    pool: Option<(Vec<f32>, Vec<f32>)>,
    inputs: usize,
}

impl ResBlock {
    fn bind(projector: &Projector, name: &str) -> Result<ResBlock> {
        let part = |part: &str| format!("{name}.{part}");
        let conv1 = Conv::bind(projector, &part("conv1"))?;
        let inputs = conv1.inputs;
        let file = projector.gguf();
        let pool = match file.tensor(&part("pool.weight")) {
            Some(_) => Some((
                projector.vector(&part("pool.weight"), 3 * inputs)?,
                projector.vector(&part("pool.bias"), inputs)?,
            )),
            None => None,
        };
        let shortcut = match file.tensor(&part("conv1x1.weight")) {
            Some(_) => Some(Conv::bind(projector, &part("conv1x1"))?),
            None => None,
        };
        let conv2 = Conv::bind(projector, &part("conv2"))?;
        Ok(ResBlock {
            norm1: AdaIn::bind(projector, &part("norm1"), inputs)?,
            norm2: AdaIn::bind(projector, &part("norm2"), conv1.outputs())?,
            conv1,
            conv2,
            shortcut,
            pool,
            inputs,
        })
    }

    fn run(&self, projector: &Projector, x: &[f32], style: &[f32]) -> Vec<f32> {
        let width = self.inputs;
        let mut r = x.to_vec();
        self.norm1.apply(projector, &mut r, style);
        leaky(projector, &mut r, 0.2);
        if let Some((kernel, bias)) = &self.pool {
            // ConvTranspose1d(3 taps, stride 2, padding 1, output padding
            // 1) of each channel: y[2i] = w1 x[i], y[2i+1] = w2 x[i] + w0
            // x[i+1].
            let tap = |k: usize| &kernel[k * width..(k + 1) * width];
            let rows = r.len() / width;
            let mut up = vec![0.0; 2 * r.len()];
            for i in 0..rows {
                let now = &r[i * width..(i + 1) * width];
                let next = r.get((i + 1) * width..(i + 2) * width);
                let (even, odd) = up[2 * i * width..(2 * i + 2) * width].split_at_mut(width);
                for c in 0..width {
                    let ahead = next.map_or(0.0, |next| next[c]);
                    even[c] = now[c] * tap(1)[c] + bias[c];
                    odd[c] = (now[c] * tap(2)[c] + ahead * tap(0)[c]) + bias[c];
                }
            }
            r = up;
        }
        let mut r = self.conv1.run(projector, &r, 1, 1, 1);
        self.norm2.apply(projector, &mut r, style);
        leaky(projector, &mut r, 0.2);
        let mut r = self.conv2.run(projector, &r, 1, 1, 1);
        let shortcut = match self.pool {
            Some(_) => twice(x, width),
            None => x.to_vec(),
        };
        let shortcut = match &self.shortcut {
            Some(conv) => conv.run(projector, &shortcut, 1, 0, 1),
            None => shortcut,
        };
        let root = std::f32::consts::FRAC_1_SQRT_2;
        r.iter_mut()
            .zip(&shortcut)
            .for_each(|(r, s)| *r = (*r + s) * root);
        r
    }
}

/// `AdaINResBlock1` of the generator: three units of an AdaIN, a snake and
/// a convolution, twice, each added to its input. The first convolution of
/// each is dilated 1, 3 and 5 times.
struct GenBlock {
    units: Vec<GenUnit>,
}

struct GenUnit {
    adain1: AdaIn,
    alpha1: Vec<f32>,
    conv1: Conv,
    dilation: usize,
    adain2: AdaIn,
    alpha2: Vec<f32>,
    conv2: Conv,
}

impl GenBlock {
    fn bind(projector: &Projector, name: &str) -> Result<GenBlock> {
        let mut units = Vec::with_capacity(3);
        for (index, dilation) in [1, 3, 5].into_iter().enumerate() {
            let part = |part: &str| format!("{name}.{part}.{index}");
            let conv1 = Conv::bind(projector, &part("convs1"))?;
            let channels = conv1.inputs;
            units.push(GenUnit {
                adain1: AdaIn::bind(projector, &part("adain1"), channels)?,
                alpha1: projector.vector(&part("alpha1"), channels)?,
                conv1,
                dilation,
                adain2: AdaIn::bind(projector, &part("adain2"), channels)?,
                alpha2: projector.vector(&part("alpha2"), channels)?,
                conv2: Conv::bind(projector, &part("convs2"))?,
            });
        }
        Ok(GenBlock { units })
    }

    fn run(&self, projector: &Projector, x: &[f32], style: &[f32]) -> Vec<f32> {
        let mut x = x.to_vec();
        for unit in &self.units {
            let mut h = x.clone();
            unit.adain1.apply(projector, &mut h, style);
            snake(projector, &mut h, &unit.alpha1);
            let (taps, dilation) = (unit.conv1.taps, unit.dilation);
            let mut h =
                unit.conv1
                    .run(projector, &h, 1, (taps * dilation - dilation) / 2, dilation);
            unit.adain2.apply(projector, &mut h, style);
            snake(projector, &mut h, &unit.alpha2);
            let h = unit
                .conv2
                .run(projector, &h, 1, (unit.conv2.taps - 1) / 2, 1);
            x.iter_mut().zip(&h).for_each(|(x, h)| *x += h);
        }
        x
    }
}

/// A stage of the generator: the upsampling, and the source's spectra
/// brought to its rate.
struct Stage {
    up: Transposed,
    noise_conv: Conv,
    noise_res: GenBlock,
    blocks: Vec<GenBlock>,
}

/// A bidirectional LSTM of one layer, as PyTorch keeps it: the gates `i`,
/// `f`, `g` and `o` one after another, a bias for both maps together.
struct Lstm {
    directions: [(Linear, Linear); 2],
}

/// The width of one direction of an LSTM.
const HALF: usize = HIDDEN / 2;

impl Lstm {
    fn bind(projector: &Projector, name: &str, inputs: usize) -> Result<Lstm> {
        let direction = |suffix: &str| -> Result<(Linear, Linear)> {
            let file = projector.gguf();
            let matrix = |part: &str, cols: usize| {
                model::matrix(file, &format!("{name}.{part}{suffix}"), 4 * HALF, cols)
            };
            let bias = projector.vector(&format!("{name}.bias_l0{suffix}"), 4 * HALF)?;
            let plain = |matrix: Matrix, bias: Option<Vec<f32>>| Linear {
                matrix,
                first_row: 0,
                rows: 4 * HALF,
                bias,
            };
            Ok((
                plain(matrix("weight_ih_l0", inputs)?, Some(bias)),
                plain(matrix("weight_hh_l0", HALF)?, None),
            ))
        };
        Ok(Lstm {
            directions: [direction("")?, direction("_reverse")?],
        })
    }

    /// The outputs for `x`, rows of the LSTM's inputs: each row the forward
    /// direction's state, then the backward one's.
    fn run(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let (input, _) = &self.directions[0];
        let rows = x.len() / input.matrix.cols;
        let mut out = vec![0.0; rows * HIDDEN];
        for (direction, (input, hidden)) in self.directions.iter().enumerate() {
            let mut gates_in = vec![0.0; rows * 4 * HALF];
            vit::multiply(
                projector,
                x,
                input.matrix.cols,
                &mut [(input, &mut gates_in)],
            );
            let (mut h, mut c) = (vec![0.0f32; HALF], vec![0.0f32; HALF]);
            let mut gates = vec![0.0f32; 4 * HALF];
            for step in 0..rows {
                let t = if direction == 0 {
                    step
                } else {
                    rows - 1 - step
                };
                projector.multiply(&h, HALF, &mut [(hidden, &mut gates)]);
                let given = &gates_in[t * 4 * HALF..(t + 1) * 4 * HALF];
                let row =
                    &mut out[t * HIDDEN + direction * HALF..t * HIDDEN + (direction + 1) * HALF];
                for j in 0..HALF {
                    let gate = |k: usize| given[k * HALF + j] + gates[k * HALF + j];
                    let (i, f) = (sigmoid(gate(0)), sigmoid(gate(1)));
                    let (g, o) = (gate(2).tanh(), sigmoid(gate(3)));
                    c[j] = f * c[j] + i * g;
                    h[j] = o * c[j].tanh();
                    row[j] = h[j];
                }
            }
        }
        out
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Kokoro's synthesizer, bound to the weights of its file.
pub struct Kokoro {
    /// The width of the text model's states, which it reads.
    inputs: usize,
    embedding: Matrix,
    cnn: Vec<(Conv, Vec<f32>, Vec<f32>)>,
    text_lstm: Lstm,
    bert_enc: Linear,
    /// The duration encoder: LSTMs, each with the AdaLayerNorm after it.
    durations: Vec<(Lstm, Linear)>,
    lstm: Lstm,
    duration_proj: Linear,
    shared: Lstm,
    f0: Vec<ResBlock>,
    f0_proj: Conv,
    energy: Vec<ResBlock>,
    energy_proj: Conv,
    f0_conv: Conv,
    energy_conv: Conv,
    encode: ResBlock,
    asr_res: Conv,
    decode: Vec<ResBlock>,
    /// The source's map of the harmonics to one wave, and its bias.
    source: (Vec<f32>, f32),
    stages: Vec<Stage>,
    post: Conv,
    istft: Istft,
    /// The voices of the file, the default first and then by their names.
    voices: Vec<String>,
}

impl Kokoro {
    /// Binds the synthesizer of `projector`, a file whose synthesizer is
    /// `kokoro`.
    pub fn bind(projector: &Projector) -> Result<Kokoro> {
        let settings = projector
            .synth()
            .ok_or_else(|| Error::invalid("this file has no synthesizer"))?;
        let inputs = settings.output;
        let name = |part: &str| format!("a.gen.{part}");
        let file = projector.gguf();
        let embedding = file
            .tensor(&name("text.embedding.weight"))
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: a.gen.text.embedding.weight"))?;
        let embedding = model::matrix(file, &name("text.embedding.weight"), embedding, HIDDEN)?;
        let mut cnn = Vec::new();
        while file
            .tensor(&name(&format!("text.cnn.{}.0.weight", cnn.len())))
            .is_some()
        {
            let layer = |part: &str| name(&format!("text.cnn.{}.{part}", cnn.len()));
            cnn.push((
                Conv::bind(projector, &layer("0"))?,
                projector.vector(&layer("1.gamma"), HIDDEN)?,
                projector.vector(&layer("1.beta"), HIDDEN)?,
            ));
        }
        let style_width = HIDDEN + STYLE;
        let mut durations = Vec::new();
        while file
            .tensor(&name(&format!(
                "pred.text_encoder.lstms.{}.weight_ih_l0",
                2 * durations.len()
            )))
            .is_some()
        {
            let index = 2 * durations.len();
            let lstm = name(&format!("pred.text_encoder.lstms.{index}"));
            let norm = name(&format!("pred.text_encoder.lstms.{}.fc", index + 1));
            durations.push((
                Lstm::bind(projector, &lstm, style_width)?,
                projector.linear(&norm, 2 * HIDDEN, STYLE)?,
            ));
        }
        let bins = file
            .tensor(&name("pred.duration_proj.linear_layer.weight"))
            .map(|tensor| tensor.rows())
            .unwrap_or(0);
        let blocks = |curve: &str| -> Result<Vec<ResBlock>> {
            (0..3)
                .map(|index| ResBlock::bind(projector, &name(&format!("pred.{curve}.{index}"))))
                .collect()
        };
        let mut decode = Vec::new();
        while file
            .tensor(&name(&format!("dec.decode.{}.conv1.weight", decode.len())))
            .is_some()
        {
            decode.push(ResBlock::bind(
                projector,
                &name(&format!("dec.decode.{}", decode.len())),
            )?);
        }
        let generator = |part: &str| name(&format!("dec.generator.{part}"));
        let mut stages = Vec::new();
        while file
            .tensor(&generator(&format!("ups.{}.weight", stages.len())))
            .is_some()
        {
            let index = stages.len();
            stages.push(Stage {
                up: Transposed::bind(projector, &generator(&format!("ups.{index}")))?,
                noise_conv: Conv::bind(projector, &generator(&format!("noise_convs.{index}")))?,
                noise_res: GenBlock::bind(projector, &generator(&format!("noise_res.{index}")))?,
                blocks: (0..3)
                    .map(|block| {
                        GenBlock::bind(
                            projector,
                            &generator(&format!("resblocks.{}", index * 3 + block)),
                        )
                    })
                    .collect::<Result<_>>()?,
            });
        }
        if cnn.is_empty()
            || durations.is_empty()
            || bins == 0
            || decode.is_empty()
            || stages.is_empty()
        {
            return Err(Error::format(
                "Kokoro's synthesizer lacks some of its parts",
            ));
        }
        let source_bias = projector.vector(&generator("m_source.l_linear.bias"), 1)?[0];
        Ok(Kokoro {
            inputs,
            embedding,
            text_lstm: Lstm::bind(projector, &name("text.lstm"), HIDDEN)?,
            cnn,
            bert_enc: projector.linear(&name("bert_enc"), HIDDEN, inputs)?,
            durations,
            lstm: Lstm::bind(projector, &name("pred.lstm"), style_width)?,
            duration_proj: projector.linear(
                &name("pred.duration_proj.linear_layer"),
                bins,
                HIDDEN,
            )?,
            shared: Lstm::bind(projector, &name("pred.shared"), style_width)?,
            f0: blocks("F0")?,
            f0_proj: Conv::bind(projector, &name("pred.F0_proj"))?,
            energy: blocks("N")?,
            energy_proj: Conv::bind(projector, &name("pred.N_proj"))?,
            f0_conv: Conv::bind(projector, &name("dec.F0_conv"))?,
            energy_conv: Conv::bind(projector, &name("dec.N_conv"))?,
            encode: ResBlock::bind(projector, &name("dec.encode"))?,
            asr_res: Conv::bind(projector, &name("dec.asr_res.0"))?,
            decode,
            source: (
                projector.vector(&generator("m_source.l_linear.weight"), HARMONICS)?,
                source_bias,
            ),
            stages,
            post: Conv::bind(projector, &generator("conv_post"))?,
            istft: Istft::new(N_FFT, HOP),
            voices: voices(projector),
        })
    }

    /// The width of the text model's states that it reads.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// The samples a second of the wave.
    pub fn rate(&self) -> u32 {
        RATE
    }

    /// The voices of the file, by their names, the default first.
    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    /// The style of the voice `name` for a text of `phonemes` phonemes:
    /// the row of its table for that length, or its last row for longer
    /// texts. The decoder's style, then the predictor's.
    pub fn style(&self, projector: &Projector, name: &str, phonemes: usize) -> Result<Vec<f32>> {
        let tensor = format!("voice.{name}");
        let info = projector
            .gguf()
            .tensor(&tensor)
            .ok_or_else(|| Error::invalid(format!("this model has no voice {name}")))?;
        let rows = info.rows();
        if rows == 0 || info.cols() != 2 * STYLE {
            return Err(Error::format(format!(
                "the voice {name} is no table of styles"
            )));
        }
        let table = model::matrix(projector.gguf(), &tensor, rows, 2 * STYLE)?;
        let row = phonemes.saturating_sub(1).min(rows - 1);
        let mut style = vec![0.0; 2 * STYLE];
        read_row(projector, &table, row, &mut style);
        Ok(style)
    }

    /// The wave of a text: its tokens, the padding token around the
    /// phonemes, the style of the voice, and the text model's state for
    /// each token. Each phoneme lasts as long as the predictor says,
    /// divided by `speed`. `rng` draws the noise of the source.
    pub fn wave(
        &self,
        projector: &Projector,
        tokens: &[u32],
        style: &[f32],
        states: &[f32],
        speed: f32,
        rng: &mut Mt19937,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        if n < 2 || style.len() != 2 * STYLE || states.len() != n * self.inputs {
            return Err(Error::invalid(format!(
                "Kokoro's synthesizer reads two tokens or more, a style of {} values and a state \
                 of {} for each token",
                2 * STYLE,
                self.inputs
            )));
        }
        if !speed.is_finite() || speed <= 0.0 {
            return Err(Error::invalid("the speed must be above zero"));
        }
        if let Some(bad) = tokens.iter().find(|&&t| t as usize >= self.embedding.rows) {
            return Err(Error::invalid(format!(
                "token {bad} is no phoneme of the model"
            )));
        }
        let (decoder_style, predictor_style) = style.split_at(STYLE);
        let cnn = self.text(projector, tokens);
        let (shared, asr) = self.prosody(projector, states, &cnn, predictor_style, speed);
        let (f0, energy) = self.curves(projector, &shared, predictor_style);
        let source = self.source(&f0, rng);
        let spectra = self.decode(projector, &asr, &f0, &energy, &source, decoder_style);
        Ok(self.istft.wave(&spectra, Padding::Center))
    }

    /// The text encoder's convolutions over the phonemes' embeddings.
    fn text(&self, projector: &Projector, tokens: &[u32]) -> Vec<f32> {
        let mut x = vec![0.0; tokens.len() * HIDDEN];
        for (row, &token) in x.chunks_exact_mut(HIDDEN).zip(tokens) {
            read_row(projector, &self.embedding, token as usize, row);
        }
        for (conv, gamma, beta) in &self.cnn {
            let mut y = conv.run(projector, &x, 1, (conv.taps - 1) / 2, 1);
            // LayerNorm over the channels, as ggml's norm computes it.
            for row in y.chunks_exact_mut(HIDDEN) {
                layer_norm(row, gamma, beta);
            }
            leaky(projector, &mut y, 0.2);
            x = y;
        }
        x
    }

    /// The predictor: the frames of each phoneme, and the rows the curves
    /// and the decoder read, one for each frame: the shared LSTM's, and the
    /// text encoder's LSTM's.
    fn prosody(
        &self,
        projector: &Projector,
        states: &[f32],
        cnn: &[f32],
        style: &[f32],
        speed: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let width = HIDDEN + STYLE;
        let n = cnn.len() / HIDDEN;
        let mut encoded = vec![0.0; n * HIDDEN];
        vit::multiply(
            projector,
            states,
            self.inputs,
            &mut [(&self.bert_enc, &mut encoded)],
        );
        // Each row, then the style.
        let mut x = side_by_side(&encoded, HIDDEN, &style.repeat(n), STYLE);
        for (lstm, norm) in &self.durations {
            let y = lstm.run(projector, &x);
            let mut scales = vec![0.0; 2 * HIDDEN];
            vit::multiply(projector, style, STYLE, &mut [(norm, &mut scales)]);
            let (gamma, beta) = scales.split_at(HIDDEN);
            for (row, out) in y.chunks_exact(HIDDEN).zip(x.chunks_exact_mut(width)) {
                // AdaLayerNorm: the mean and variance in double precision.
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / HIDDEN as f64;
                let variance = row
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / HIDDEN as f64;
                let scale = 1.0 / (variance + f64::from(EPS)).sqrt();
                for j in 0..HIDDEN {
                    let v = ((f64::from(row[j]) - mean) * scale) as f32;
                    out[j] = (1.0 + gamma[j]) * v + beta[j];
                }
            }
        }
        // The frames of each phoneme: the sum of the sigmoids of its bins,
        // rounded half to even as torch.round, at least one.
        let y = self.lstm.run(projector, &x);
        let bins = self.duration_proj.rows;
        let mut logits = vec![0.0; n * bins];
        vit::multiply(
            projector,
            &y,
            HIDDEN,
            &mut [(&self.duration_proj, &mut logits)],
        );
        let frames: Vec<usize> = logits
            .chunks_exact(bins)
            .map(|row| {
                let sum: f32 = row.iter().map(|&v| sigmoid(v)).sum();
                ((sum / speed).round_ties_even() as i64).max(1) as usize
            })
            .collect();
        let shared = self.shared.run(projector, &align(&x, width, &frames));
        let text = self.text_lstm.run(projector, cnn);
        (shared, align(&text, HIDDEN, &frames))
    }

    /// The pitch and the energy, two values for each frame.
    fn curves(&self, projector: &Projector, shared: &[f32], style: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let curve = |blocks: &[ResBlock], proj: &Conv| {
            let mut x = shared.to_vec();
            for block in blocks {
                x = block.run(projector, &x, style);
            }
            proj.run(projector, &x, 1, 0, 1)
        };
        (
            curve(&self.f0, &self.f0_proj),
            curve(&self.energy, &self.energy_proj),
        )
    }

    /// The source: the harmonics of the pitch, with noise where it is
    /// unvoiced, as one wave through a map and a tanh, and the magnitudes
    /// and phases of its spectra, 11 of each a row. This follows
    /// llama.cpp's arithmetic step by step, in floats, so that its noise
    /// and its phases are the same: the phase of a bin whose imaginary part
    /// is zero is π or -π by the sign of that zero.
    fn source(&self, f0: &[f32], rng: &mut Mt19937) -> Vec<f32> {
        Kokoro::source_of(&self.source.0, self.source.1, f0, rng)
    }

    /// [`source`](Self::source) with the map of the harmonics, `weights`
    /// and `bias`.
    fn source_of(weights: &[f32], bias: f32, f0: &[f32], rng: &mut Mt19937) -> Vec<f32> {
        let steps = f0.len();
        let samples = steps * UPSAMPLE;
        // SineGen: the phase adds up at the pitch's rate, then it is
        // interpolated to the samples. Kokoro's random start phase is
        // dropped by its own downsampling.
        let mut phase = vec![0.0f32; steps * HARMONICS];
        let pi = std::f32::consts::PI;
        for h in 0..HARMONICS {
            let mut sum = 0.0f32;
            for (i, &f) in f0.iter().enumerate() {
                let mut rad = f * (h + 1) as f32 / RATE as f32;
                rad -= rad.floor();
                sum += rad;
                phase[i * HARMONICS + h] = sum * 2.0 * pi * UPSAMPLE as f32;
            }
        }
        let mut gauss = Normal::new(0.0, 1.0);
        let mut wave = vec![0.0f32; samples];
        for (t, out) in wave.iter_mut().enumerate() {
            let at = ((t as f32 + 0.5) / UPSAMPLE as f32 - 0.5).max(0.0);
            let i0 = (at as usize).min(steps - 1);
            let i1 = (i0 + 1).min(steps - 1);
            let frac = at - i0 as f32;
            let voiced = if f0[t / UPSAMPLE] > 10.0 { 1.0f32 } else { 0.0 };
            let noise = voiced * 0.003 + (1.0 - voiced) * 0.1 / 3.0;
            let mut merged = bias;
            for h in 0..HARMONICS {
                let ph =
                    (1.0 - frac) * phase[i0 * HARMONICS + h] + frac * phase[i1 * HARMONICS + h];
                merged += weights[h] * (0.1 * ph.sin() * voiced + noise * gauss.sample(rng));
            }
            *out = merged.tanh();
        }
        // Its spectra: a periodic Hann window, centered with the wave
        // reflected at its ends, a plain transform of 20 points.
        let bins = N_FFT / 2 + 1;
        let frames = samples / HOP + 1;
        let angle = |i: usize| 2.0 * pi * i as f32 / N_FFT as f32;
        let window: Vec<f32> = (0..N_FFT).map(|i| 0.5 - 0.5 * angle(i).cos()).collect();
        let cos: Vec<f32> = (0..N_FFT).map(|i| angle(i).cos()).collect();
        let sin: Vec<f32> = (0..N_FFT).map(|i| angle(i).sin()).collect();
        let mut spectra = vec![0.0f32; frames * 2 * bins];
        let last = samples as i64 - 1;
        for (frame, out) in spectra.chunks_exact_mut(2 * bins).enumerate() {
            let mut values = [0.0f32; N_FFT];
            for (i, value) in values.iter_mut().enumerate() {
                let mut at = (frame * HOP) as i64 - (N_FFT / 2) as i64 + i as i64;
                if at < 0 {
                    at = -at;
                }
                if at > last {
                    at = 2 * last - at;
                }
                *value = wave[at as usize] * window[i];
            }
            for k in 0..bins {
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for (i, &value) in values.iter().enumerate() {
                    let a = (k * i) % N_FFT;
                    re += value * cos[a];
                    im -= value * sin[a];
                }
                out[k] = (re * re + im * im).sqrt();
                out[bins + k] = im.atan2(re);
            }
        }
        spectra
    }

    /// The decoder: the rows of the text, the pitch and the energy through
    /// its blocks, then the generator, to a spectrum of each step of 5
    /// samples. A row of the output holds the logs of 11 magnitudes and 11
    /// values whose sines are the phases.
    fn decode(
        &self,
        projector: &Projector,
        asr: &[f32],
        f0: &[f32],
        energy: &[f32],
        source: &[f32],
        style: &[f32],
    ) -> Vec<Complex> {
        // The curves at the frame rate: convolutions of stride 2.
        let f0 = self.f0_conv.run(projector, f0, 2, 1, 1);
        let energy = self.energy_conv.run(projector, energy, 2, 1, 1);
        let curves = side_by_side(&f0, 1, &energy, 1);
        let x = side_by_side(asr, HIDDEN, &curves, 2);
        let mut x = self.encode.run(projector, &x, style);
        let residual = self.asr_res.run(projector, asr, 1, 0, 1);
        let residual = side_by_side(&residual, self.asr_res.outputs(), &curves, 2);
        let with = self.asr_res.outputs() + 2;
        for block in &self.decode {
            let width = x.len() / (residual.len() / with);
            x = block.run(projector, &side_by_side(&x, width, &residual, with), style);
        }
        for (index, stage) in self.stages.iter().enumerate() {
            leaky(projector, &mut x, 0.1);
            let taps = stage.noise_conv.taps;
            let stride = if taps > 1 { taps / 2 } else { 1 };
            let pad = if taps > 1 { stride.div_ceil(2) } else { 0 };
            let noise = stage.noise_conv.run(projector, source, stride, pad, 1);
            let noise = stage.noise_res.run(projector, &noise, style);
            let mut up = stage.up.run(projector, &x);
            let width = stage.up.outputs;
            if index + 1 == self.stages.len() {
                // A row reflected before the first: the reflection pad of
                // one.
                let mut padded = up[width..2 * width].to_vec();
                padded.extend_from_slice(&up);
                up = padded;
            }
            up.iter_mut().zip(&noise).for_each(|(x, n)| *x += n);
            let mut sum = vec![0.0f32; up.len()];
            for block in &stage.blocks {
                let y = block.run(projector, &up, style);
                sum.iter_mut().zip(&y).for_each(|(s, y)| *s += y);
            }
            // Their mean, as llama.cpp scales by a third.
            sum.iter_mut().for_each(|s| *s *= 1.0 / 3.0);
            x = sum;
        }
        leaky(projector, &mut x, 0.01);
        let rows = self.post.run(projector, &x, 1, (self.post.taps - 1) / 2, 1);
        let bins = N_FFT / 2 + 1;
        rows.chunks_exact(2 * bins)
            .flat_map(|row| {
                let (logs, phases) = row.split_at(bins);
                logs.iter().zip(phases).map(|(&log, &phase)| {
                    let (magnitude, phase) = (log.exp(), phase.sin());
                    Complex::new(magnitude * phase.cos(), magnitude * phase.sin())
                })
            })
            .collect()
    }

    /// The samples of the wave for each frame of the predictor: a frame is
    /// two steps of the pitch.
    pub fn samples_per_frame(&self) -> usize {
        2 * UPSAMPLE
    }
}

/// LayerNorm of one row, as ggml's `ggml_norm` and then the gains and the
/// shifts, in llama.cpp's order.
fn layer_norm(row: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = row.len();
    let mean = (row.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64) as f32;
    let mut squares = 0.0f64;
    for v in row.iter_mut() {
        *v -= mean;
        squares += f64::from(*v * *v);
    }
    let scale = 1.0 / ((squares / n as f64) as f32 + EPS).sqrt();
    for ((v, g), b) in row.iter_mut().zip(gamma).zip(beta) {
        *v = *v * scale * g + b;
    }
}

/// Rows of `x`, `width` wide, each repeated as many times as `frames` says.
fn align(x: &[f32], width: usize, frames: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames.iter().sum::<usize>() * width);
    for (row, &count) in x.chunks_exact(width).zip(frames) {
        for _ in 0..count {
            out.extend_from_slice(row);
        }
    }
    out
}

/// Row `row` of `matrix`, in the projector's file, as floats.
fn read_row(projector: &Projector, matrix: &Matrix, row: usize, out: &mut [f32]) {
    let bytes = projector.gguf().mapping().as_slice();
    let at = matrix.offset + row * matrix.row_bytes;
    dequantize_row(matrix.ty, &bytes[at..at + matrix.row_bytes], out);
}

/// The names of the file's voices, its tensors `voice.<name>`: the default
/// one first, then the rest by their bytes, as llama.cpp lists them.
pub(super) fn voices(projector: &Projector) -> Vec<String> {
    let file = projector.gguf();
    let mut names: Vec<String> = file
        .tensors()
        .iter()
        .filter_map(|tensor| tensor.name.strip_prefix("voice."))
        .map(str::to_string)
        .collect();
    names.sort();
    names.dedup();
    if let Some(default) = file.get_str("clip.gen.audio.default_voice") {
        if let Some(at) = names.iter().position(|name| name == default) {
            let name = names.remove(at);
            names.insert(0, name);
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// A file of float tensors of the given shapes, filled at random.
    fn projector(tensors: &[(&str, &[u64])]) -> Projector {
        let mut rng = Rng(5);
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "kokoro");
        for key in ["projection_dim", "embedding_length", "feed_forward_length"] {
            file.u32(&format!("clip.gen.audio.{key}"), 8);
        }
        file.u32("clip.gen.audio.block_count", 1);
        file.u32("clip.gen.audio.attention.head_count", 1);
        file.f32("clip.gen.audio.attention.layer_norm_epsilon", EPS);
        for (name, dims) in tensors {
            let count = dims.iter().product::<u64>() as usize;
            file.tensor_f32(name, dims, &rng.floats(count, -0.5, 0.5));
        }
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 3).unwrap()
    }

    fn floats(projector: &Projector, name: &str) -> Vec<f64> {
        let info = projector.gguf().tensor(name).unwrap();
        let data = projector.gguf().tensor_data(info);
        let values = data.chunks_exact(4);
        values
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
            .collect()
    }

    fn close(got: &[f32], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((f64::from(*a) - b).abs() < 1e-4, "{a} for {b}");
        }
    }

    /// A convolution with a stride, padding and dilation, against its sum.
    #[test]
    fn convolutions_are_pytorchs() {
        let (taps, inputs, outputs, rows) = (3usize, 4usize, 5usize, 11usize);
        let file = projector(&[
            ("c.weight", &[taps as u64, inputs as u64, outputs as u64]),
            ("c.bias", &[outputs as u64]),
        ]);
        let conv = Conv::bind(&file, "c").unwrap();
        let x = Rng(9).floats(rows * inputs, -1.0, 1.0);
        let (weight, bias) = (floats(&file, "c.weight"), floats(&file, "c.bias"));
        for (stride, pad, dilation) in [(1, 1, 1), (2, 1, 1), (1, 3, 3), (2, 2, 2), (1, 0, 1)] {
            let got = conv.run(&file, &x, stride, pad, dilation);
            let count = (rows + 2 * pad - dilation * (taps - 1) - 1) / stride + 1;
            let mut want = vec![0.0f64; count * outputs];
            for t in 0..count {
                for o in 0..outputs {
                    let mut sum = bias[o];
                    for i in 0..inputs {
                        for k in 0..taps {
                            let at = (t * stride + k * dilation) as i64 - pad as i64;
                            if (0..rows as i64).contains(&at) {
                                let w = weight[(o * inputs + i) * taps + k];
                                sum += w * f64::from(x[at as usize * inputs + i]);
                            }
                        }
                    }
                    want[t * outputs + o] = sum;
                }
            }
            close(&got, &want);
        }
    }

    /// The upsampling, a transposed convolution whose kernel is twice its
    /// stride, padded by half the stride, against its sum.
    #[test]
    fn upsampling_is_pytorchs() {
        let (stride, inputs, outputs, rows) = (3usize, 4usize, 2usize, 5usize);
        let taps = 2 * stride;
        let file = projector(&[
            ("u.weight", &[taps as u64, outputs as u64, inputs as u64]),
            ("u.bias", &[outputs as u64]),
        ]);
        let up = Transposed::bind(&file, "u").unwrap();
        let x = Rng(4).floats(rows * inputs, -1.0, 1.0);
        let got = up.run(&file, &x);
        let (weight, bias) = (floats(&file, "u.weight"), floats(&file, "u.bias"));
        let full = (rows - 1) * stride + taps;
        let mut sums = vec![0.0f64; full * outputs];
        for t in 0..rows {
            for k in 0..taps {
                for o in 0..outputs {
                    for i in 0..inputs {
                        let w = weight[(i * outputs + o) * taps + k];
                        sums[(t * stride + k) * outputs + o] += w * f64::from(x[t * inputs + i]);
                    }
                }
            }
        }
        let trim = stride / 2;
        let want: Vec<f64> = sums[trim * outputs..(full - trim) * outputs]
            .chunks_exact(outputs)
            .flat_map(|row| {
                row.iter()
                    .zip(&bias)
                    .map(|(v, b)| v + b)
                    .collect::<Vec<_>>()
            })
            .collect();
        close(&got, &want);
    }

    /// An LSTM of both directions, against PyTorch's equations in doubles.
    #[test]
    fn lstms_are_pytorchs() {
        let (inputs, rows) = (3usize, 4usize);
        let gates = 4 * HALF as u64;
        let mut tensors: Vec<(String, Vec<u64>)> = Vec::new();
        for suffix in ["", "_reverse"] {
            tensors.push((
                format!("l.weight_ih_l0{suffix}"),
                vec![inputs as u64, gates],
            ));
            tensors.push((format!("l.weight_hh_l0{suffix}"), vec![HALF as u64, gates]));
            tensors.push((format!("l.bias_l0{suffix}"), vec![gates]));
        }
        let named: Vec<(&str, &[u64])> =
            tensors.iter().map(|(n, d)| (n.as_str(), &d[..])).collect();
        let file = projector(&named);
        let lstm = Lstm::bind(&file, "l", inputs).unwrap();
        let x = Rng(8).floats(rows * inputs, -1.0, 1.0);
        let got = lstm.run(&file, &x);
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mut want = vec![0.0f64; rows * HIDDEN];
        for (direction, suffix) in ["", "_reverse"].into_iter().enumerate() {
            let ih = floats(&file, &format!("l.weight_ih_l0{suffix}"));
            let hh = floats(&file, &format!("l.weight_hh_l0{suffix}"));
            let bias = floats(&file, &format!("l.bias_l0{suffix}"));
            let (mut h, mut c) = (vec![0.0f64; HALF], vec![0.0f64; HALF]);
            for step in 0..rows {
                let t = if direction == 0 {
                    step
                } else {
                    rows - 1 - step
                };
                let gate = |g: usize, j: usize, h: &[f64]| {
                    let row = g * HALF + j;
                    let a: f64 = (0..inputs)
                        .map(|i| ih[row * inputs + i] * f64::from(x[t * inputs + i]))
                        .sum();
                    let b: f64 = (0..HALF).map(|i| hh[row * HALF + i] * h[i]).sum();
                    a + b + bias[row]
                };
                let mut next = vec![0.0f64; HALF];
                for j in 0..HALF {
                    let (i, f) = (sigmoid(gate(0, j, &h)), sigmoid(gate(1, j, &h)));
                    let (g, o) = (gate(2, j, &h).tanh(), sigmoid(gate(3, j, &h)));
                    c[j] = f * c[j] + i * g;
                    next[j] = o * c[j].tanh();
                }
                h = next;
                want[t * HIDDEN + direction * HALF..t * HIDDEN + (direction + 1) * HALF]
                    .copy_from_slice(&h);
            }
        }
        close(&got, &want);
    }

    /// The norm of each channel over time, with a scale and a shift.
    #[test]
    fn instance_norms_are_ggmls() {
        let file = projector(&[]);
        let (channels, rows) = (3usize, 6usize);
        let mut x = Rng(2).floats(rows * channels, -2.0, 2.0);
        let original = x.clone();
        let (gamma, beta) = ([0.5, -0.25, 0.0], [1.0, 0.0, -1.0]);
        instance_norm(&file, &mut x, channels, &gamma, &beta);
        for c in 0..channels {
            let column: Vec<f64> = (0..rows)
                .map(|t| f64::from(original[t * channels + c]))
                .collect();
            let mean = column.iter().sum::<f64>() / rows as f64;
            let variance = column.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / rows as f64;
            for t in 0..rows {
                let normed = (column[t] - mean) / (variance + f64::from(EPS)).sqrt();
                let want = normed * (1.0 + f64::from(gamma[c])) + f64::from(beta[c]);
                assert!((f64::from(x[t * channels + c]) - want).abs() < 1e-5);
            }
        }
    }

    /// The source's noise and phases follow llama.cpp's floats, so the same
    /// seed makes the same wave, and another seed another one.
    #[test]
    fn the_source_draws_the_same_noise_from_the_same_seed() {
        let f0: Vec<f32> = (0..8)
            .map(|i| if i < 3 { 0.0 } else { 120.0 + i as f32 })
            .collect();
        let kokoro_source = |seed| {
            let source = Kokoro::source_of(&[0.1; HARMONICS], 0.05, &f0, &mut Mt19937::new(seed));
            source.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(kokoro_source(42), kokoro_source(42));
        assert_ne!(kokoro_source(42), kokoro_source(43));
        // Each step of the pitch is 300 samples, and a frame 5 of them.
        assert_eq!(
            kokoro_source(1).len(),
            (f0.len() * UPSAMPLE / HOP + 1) * 2 * (N_FFT / 2 + 1)
        );
    }
}
