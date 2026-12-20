//! CAM++, Chatterbox's encoder of speakers: speech at 16 kHz to the
//! x-vector of 192 values that tells its flow whose voice to speak in.
//! Resemble AI's `s3gen/xvector.py`, from 3D-Speaker, as llama.cpp's
//! `chatterbox_spkenc` graph runs it.
//!
//! ```text
//! f  = fbank(samples) - its mean over time        80 bands, 100 frames a second
//! x  = FCM(f)                                     2D convolutions: 320 channels
//! x  = relu(bn(conv(x)))                          5 taps, stride 2: 50 a second
//! x  = 3 dense blocks of CAM layers, each block followed by a transition
//! v  = bn(linear([mean(x), std(x)]))              192 values
//! ```
//!
//! The filter banks are Kaldi's, as `torchaudio.compliance.kaldi.fbank`
//! computes them with its defaults: frames of 25 ms, 10 ms apart, their
//! mean taken out, pre-emphasis of 0.97 and Povey's window, the power of a
//! spectrum of 512 points in 80 triangles of the mel scale from 20 Hz, and
//! its log. FCM is two pairs of residual blocks of 2D convolutions over
//! frequency and time, which halve the frequencies. A CAM layer has a
//! bottleneck, a convolution of three taps, and a gate made of the mean of
//! the whole clip and of segments of 100 frames. Each layer of a dense
//! block adds 32 channels to its input.

use super::super::{Projector, SharedOut, vit};
use super::conv::{Conv, Walk};
use crate::audio::fft::{Complex, RealFft};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The tensors of the encoder, under `a.spk.`.
const PREFIX: &str = "a.spk";

/// Kaldi's frames: 25 ms and 10 ms at 16 kHz, padded to a power of two.
const FRAME: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;
const BANDS: usize = 80;

/// The epsilon of every batch norm.
const EPS: f32 = 1e-5;

/// The dilations of the dense blocks.
const DILATIONS: [usize; 3] = [1, 2, 2];

/// The frames of the segments a CAM layer averages.
const SEGMENT: usize = 100;

/// A batch norm in evaluation: a scale and a shift for each channel.
struct BatchNorm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl BatchNorm {
    /// Binds `{name}.running_mean` and `.running_var`, with `.weight` and
    /// `.bias` where it has them.
    fn bind(projector: &Projector, name: &str, channels: usize) -> Result<BatchNorm> {
        let file = projector.gguf();
        let mean = projector.vector(&format!("{name}.running_mean"), channels)?;
        let var = projector.vector(&format!("{name}.running_var"), channels)?;
        let weight = match file.tensor(&format!("{name}.weight")) {
            Some(_) => projector.vector(&format!("{name}.weight"), channels)?,
            None => vec![1.0; channels],
        };
        let bias = match file.tensor(&format!("{name}.bias")) {
            Some(_) => projector.vector(&format!("{name}.bias"), channels)?,
            None => vec![0.0; channels],
        };
        let scale: Vec<f32> = weight
            .iter()
            .zip(&var)
            .map(|(w, v)| w / (v + EPS).sqrt())
            .collect();
        let shift = bias
            .iter()
            .zip(&mean)
            .zip(&scale)
            .map(|((b, m), s)| b - m * s)
            .collect();
        Ok(BatchNorm { scale, shift })
    }

    /// The norm of rows of channels, in place, and ReLU after it where
    /// `relu` is set.
    fn apply(&self, x: &mut [f32], relu: bool) {
        let channels = self.scale.len();
        for row in x.chunks_exact_mut(channels) {
            for ((v, s), b) in row.iter_mut().zip(&self.scale).zip(&self.shift) {
                let y = *v * s + b;
                *v = if relu { y.max(0.0) } else { y };
            }
        }
    }
}

/// A 2D convolution of three by three taps, or one by one, over frequency
/// and time, kept as the matrix of its output channels.
struct Conv2d {
    weights: Linear,
    inputs: usize,
    taps: usize,
}

/// A plane of channels over frequency and time: a row of channels for each
/// place, frequencies of a frame together, frame after frame.
struct Plane {
    data: Vec<f32>,
    channels: usize,
    bands: usize,
    frames: usize,
}

impl Conv2d {
    /// Binds `{name}.weight`, `[taps, taps, inputs, outputs]` innermost first.
    fn bind(projector: &Projector, name: &str, inputs: usize, outputs: usize) -> Result<Conv2d> {
        let full = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&full)
            .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
        let taps = match tensor.dims[..] {
            [w, h, i, o] if w == h && i == inputs && o == outputs => w,
            _ => {
                return Err(Error::format(format!(
                    "tensor {full} has shape {:?}, not a 2D convolution of {inputs} channels",
                    tensor.dims
                )));
            }
        };
        Ok(Conv2d {
            weights: vit::matrix_of(projector, &full, outputs)?,
            inputs,
            taps,
        })
    }

    /// The convolution of `x`, `stride` apart over the frequencies and one
    /// over time, with as many zeros around as the kernel reaches past its
    /// middle.
    fn apply(&self, projector: &Projector, x: &Plane, stride: usize) -> Plane {
        let pad = self.taps / 2;
        let bands = (x.bands + 2 * pad - self.taps) / stride + 1;
        let frames = x.frames;
        let outputs = self.weights.rows;
        let cols = self.inputs * self.taps * self.taps;
        let places = bands * frames;
        let mut out = vec![0.0f32; places * outputs];
        let piece = ((4 << 20) / cols).max(1);
        let mut gathered = vec![0.0f32; piece.min(places) * cols];
        for (index, out) in out.chunks_mut(piece * outputs).enumerate() {
            let first = index * piece;
            let count = out.len() / outputs;
            let gathered = &mut gathered[..count * cols];
            for (at, row) in gathered.chunks_exact_mut(cols).enumerate() {
                let place = first + at;
                let (frame, band) = (place / bands, place % bands);
                // The kernel keeps an input channel's taps together, rows
                // of frequency, each a row of time.
                for (c, taps) in row.chunks_exact_mut(self.taps * self.taps).enumerate() {
                    for kh in 0..self.taps {
                        let f = (band * stride + kh).checked_sub(pad).filter(|&f| f < x.bands);
                        for kw in 0..self.taps {
                            let t = (frame + kw).checked_sub(pad).filter(|&t| t < frames);
                            taps[kh * self.taps + kw] = match (f, t) {
                                (Some(f), Some(t)) => x.data[(t * x.bands + f) * x.channels + c],
                                _ => 0.0,
                            };
                        }
                    }
                }
            }
            vit::multiply(projector, gathered, cols, &mut [(&self.weights, out)]);
        }
        Plane {
            data: out,
            channels: outputs,
            bands,
            frames,
        }
    }
}

/// A residual block of FCM: two convolutions with batch norms, and a
/// shortcut of one tap where the block shrinks the frequencies.
struct ResBlock {
    conv1: Conv2d,
    bn1: BatchNorm,
    conv2: Conv2d,
    bn2: BatchNorm,
    shortcut: Option<(Conv2d, BatchNorm)>,
    stride: usize,
}

/// A layer of a dense block: what it adds to its input.
struct CamLayer {
    norm1: BatchNorm,
    bottleneck: Conv,
    norm2: BatchNorm,
    local: Conv,
    context1: Conv,
    context2: Conv,
    dilation: usize,
}

/// A dense block and the transition after it.
struct DenseBlock {
    layers: Vec<CamLayer>,
    transit_norm: BatchNorm,
    transit: Conv,
}

/// CAM++, bound to the weights of its file.
pub(crate) struct CamPlus {
    conv1: Conv2d,
    bn1: BatchNorm,
    blocks2d: Vec<ResBlock>,
    conv2: Conv2d,
    bn2: BatchNorm,
    tdnn: Conv,
    tdnn_norm: BatchNorm,
    dense_blocks: Vec<DenseBlock>,
    out_norm: BatchNorm,
    dense: Linear,
    dense_norm: BatchNorm,
    /// Kaldi's front end.
    window: Vec<f32>,
    banks: Vec<(usize, Vec<f32>)>,
    fft: RealFft,
}

impl CamPlus {
    /// Binds CAM++ of `projector`, whose speaker encoder is
    /// `chatterbox_spkenc`. The widths come from its tensors.
    pub(crate) fn bind(projector: &Projector) -> Result<CamPlus> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let dims = |part: &str| -> Result<Vec<usize>> {
            let full = name(part);
            let tensor = file
                .tensor(&full)
                .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
            Ok(tensor.dims.clone())
        };
        let channels = dims("head.conv1.weight")?.get(3).copied().unwrap_or(0);
        let res_block = |prefix: &str, stride: usize| -> Result<ResBlock> {
            let part = |what: &str| name(&format!("head.{prefix}.{what}"));
            let shortcut = match file.tensor(&part("shortcut.0.weight")) {
                Some(_) => Some((
                    Conv2d::bind(projector, &part("shortcut.0"), channels, channels)?,
                    BatchNorm::bind(projector, &part("shortcut.1"), channels)?,
                )),
                None => None,
            };
            Ok(ResBlock {
                conv1: Conv2d::bind(projector, &part("conv1"), channels, channels)?,
                bn1: BatchNorm::bind(projector, &part("bn1"), channels)?,
                conv2: Conv2d::bind(projector, &part("conv2"), channels, channels)?,
                bn2: BatchNorm::bind(projector, &part("bn2"), channels)?,
                shortcut,
                stride,
            })
        };
        // Each layer of FCM shrinks the frequencies in its first block.
        let blocks2d = vec![
            res_block("layer1.0", 2)?,
            res_block("layer1.1", 1)?,
            res_block("layer2.0", 2)?,
            res_block("layer2.1", 1)?,
        ];
        // Three halvings of the frequencies: 80 bands become 10.
        let width = channels * (BANDS / 8);
        let tdnn_out = dims("xvector.tdnn.linear.weight")?.get(2).copied().unwrap_or(0);
        let mut channels_now = tdnn_out;
        let mut dense_blocks = Vec::new();
        for (index, &dilation) in DILATIONS.iter().enumerate() {
            let block = index + 1;
            let mut layers = Vec::new();
            for layer in 1.. {
                let part = |what: &str| format!("xvector.block{block}.tdnnd{layer}.{what}");
                if file.tensor(&name(&part("linear1.weight"))).is_none() {
                    break;
                }
                let bottleneck = dims(&part("linear1.weight"))?.get(2).copied().unwrap_or(0);
                let growth = dims(&part("cam_layer.linear_local.weight"))?.get(2).copied().unwrap_or(0);
                let reduced = dims(&part("cam_layer.linear1.weight"))?.get(2).copied().unwrap_or(0);
                layers.push(CamLayer {
                    norm1: BatchNorm::bind(projector, &name(&part("nonlinear1.batchnorm")), channels_now)?,
                    bottleneck: Conv::bind(projector, &name(&part("linear1")), channels_now, bottleneck)?,
                    norm2: BatchNorm::bind(projector, &name(&part("nonlinear2.batchnorm")), bottleneck)?,
                    local: Conv::bind(projector, &name(&part("cam_layer.linear_local")), bottleneck, growth)?,
                    context1: Conv::bind(projector, &name(&part("cam_layer.linear1")), bottleneck, reduced)?,
                    context2: Conv::bind(projector, &name(&part("cam_layer.linear2")), reduced, growth)?,
                    dilation,
                });
                channels_now += growth;
            }
            let transit = format!("xvector.transit{block}");
            let halved = dims(&format!("{transit}.linear.weight"))?.get(2).copied().unwrap_or(0);
            dense_blocks.push(DenseBlock {
                layers,
                transit_norm: BatchNorm::bind(projector, &name(&format!("{transit}.nonlinear.batchnorm")), channels_now)?,
                transit: Conv::bind(projector, &name(&format!("{transit}.linear")), channels_now, halved)?,
            });
            channels_now = halved;
        }
        let embedding = dims("xvector.dense.linear.weight")?.get(2).copied().unwrap_or(0);
        let dense = vit::matrix_of(projector, &name("xvector.dense.linear.weight"), embedding)?;
        if dense.matrix.cols != 2 * channels_now {
            return Err(Error::format("CAM++'s last map does not read the statistics"));
        }
        Ok(CamPlus {
            conv1: Conv2d::bind(projector, &name("head.conv1"), 1, channels)?,
            bn1: BatchNorm::bind(projector, &name("head.bn1"), channels)?,
            blocks2d,
            conv2: Conv2d::bind(projector, &name("head.conv2"), channels, channels)?,
            bn2: BatchNorm::bind(projector, &name("head.bn2"), channels)?,
            tdnn: Conv::bind(projector, &name("xvector.tdnn.linear"), width, tdnn_out)?,
            tdnn_norm: BatchNorm::bind(projector, &name("xvector.tdnn.nonlinear.batchnorm"), tdnn_out)?,
            dense_blocks,
            out_norm: BatchNorm::bind(projector, &name("xvector.out_nonlinear.batchnorm"), channels_now)?,
            dense,
            dense_norm: BatchNorm::bind(projector, &name("xvector.dense.nonlinear.batchnorm"), embedding)?,
            window: povey(),
            banks: kaldi_banks(),
            fft: RealFft::new(FFT),
        })
    }

    /// The x-vector of `samples`, speech at 16 kHz: 192 values, not made a
    /// unit. `None` for less than a frame of speech, or too little for the
    /// encoder's statistics.
    pub(crate) fn xvector(&self, projector: &Projector, samples: &[f32]) -> Option<Vec<f32>> {
        let features = self.fbank(samples)?;
        let frames = features.len() / BANDS;
        // The bands of a frame are its plane's frequencies, of one channel.
        let plane = Plane {
            data: features,
            channels: 1,
            bands: BANDS,
            frames,
        };
        let mut x = self.conv1.apply(projector, &plane, 1);
        self.bn1.apply(&mut x.data, true);
        for block in &self.blocks2d {
            x = res_block(projector, block, &x);
        }
        let mut x = self.conv2.apply(projector, &x, 2);
        self.bn2.apply(&mut x.data, true);
        // A row of channels for each frame: a channel's frequencies
        // together, as PyTorch's reshape of (channels, bands, frames).
        let width = x.channels * x.bands;
        let mut rows = vec![0.0f32; frames * width];
        for frame in 0..frames {
            for band in 0..x.bands {
                for c in 0..x.channels {
                    rows[frame * width + c * x.bands + band] =
                        x.data[(frame * x.bands + band) * x.channels + c];
                }
            }
        }
        let walk = Walk {
            stride: 2,
            dilation: 1,
            left: 2,
            right: 2,
        };
        let mut x = self.tdnn.apply(projector, &rows, walk);
        self.tdnn_norm.apply(&mut x, true);
        for block in &self.dense_blocks {
            for layer in &block.layers {
                let added = cam_layer(projector, layer, &x);
                let width = layer.norm1.scale.len();
                x = join(&x, width, &added, layer.local.outputs());
            }
            block.transit_norm.apply(&mut x, true);
            x = block.transit.apply(projector, &x, Walk::padded(0, 0));
        }
        self.out_norm.apply(&mut x, true);
        let channels = self.out_norm.scale.len();
        let rows = x.len() / channels;
        if rows < 2 {
            return None;
        }
        // Statistics pooling: the mean and the unbiased deviation of each
        // channel over time.
        let mut stats = vec![0.0f32; 2 * channels];
        for c in 0..channels {
            let values = (0..rows).map(|r| f64::from(x[r * channels + c]));
            let mean = values.clone().sum::<f64>() / rows as f64;
            let var = values.map(|v| (v - mean).powi(2)).sum::<f64>() / (rows - 1) as f64;
            stats[c] = mean as f32;
            stats[channels + c] = var.sqrt() as f32;
        }
        let mut out = vec![0.0f32; self.dense.rows];
        projector.multiply(&stats, stats.len(), &mut [(&self.dense, &mut out)]);
        self.dense_norm.apply(&mut out, false);
        Some(out)
    }

    /// Kaldi's filter banks of `samples`, as torchaudio computes them with
    /// its defaults, less their mean over time: a row of 80 for each frame.
    /// The frames start at the first sample and end before the last
    /// (`snip_edges`). `None` for less than a frame.
    pub(crate) fn fbank(&self, samples: &[f32]) -> Option<Vec<f32>> {
        if samples.len() < FRAME {
            return None;
        }
        let frames = 1 + (samples.len() - FRAME) / SHIFT;
        let mut out = vec![0.0f32; frames * BANDS];
        let mut frame = vec![0.0f32; FFT];
        let mut spectrum = vec![Complex::default(); FFT / 2 + 1];
        for (index, row) in out.chunks_exact_mut(BANDS).enumerate() {
            let x = &samples[index * SHIFT..index * SHIFT + FRAME];
            let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / FRAME as f64;
            frame.fill(0.0);
            // Pre-emphasis: the first sample is weighed against itself.
            let centered = |i: usize| f64::from(x[i]) - mean;
            frame[0] = ((centered(0) - 0.97 * centered(0)) * f64::from(self.window[0])) as f32;
            for i in 1..FRAME {
                frame[i] = ((centered(i) - 0.97 * centered(i - 1)) * f64::from(self.window[i])) as f32;
            }
            self.fft.forward(&frame, &mut spectrum);
            for (value, (first, weights)) in row.iter_mut().zip(&self.banks) {
                let energy: f64 = weights
                    .iter()
                    .zip(&spectrum[*first..])
                    .map(|(&w, bin)| f64::from(w) * f64::from(bin.norm()))
                    .sum();
                *value = energy.max(f64::from(f32::EPSILON)).ln() as f32;
            }
        }
        for band in 0..BANDS {
            let mean = (0..frames).map(|f| f64::from(out[f * BANDS + band])).sum::<f64>() / frames as f64;
            for f in 0..frames {
                out[f * BANDS + band] -= mean as f32;
            }
        }
        Some(out)
    }
}

/// FCM's residual block.
fn res_block(projector: &Projector, block: &ResBlock, x: &Plane) -> Plane {
    let mut h = block.conv1.apply(projector, x, block.stride);
    block.bn1.apply(&mut h.data, true);
    let mut h = block.conv2.apply(projector, &h, 1);
    block.bn2.apply(&mut h.data, false);
    match &block.shortcut {
        Some((conv, norm)) => {
            let mut s = conv.apply(projector, x, block.stride);
            norm.apply(&mut s.data, false);
            h.data.iter_mut().zip(&s.data).for_each(|(h, s)| *h += s);
        }
        None => h.data.iter_mut().zip(&x.data).for_each(|(h, s)| *h += s),
    }
    h.data.iter_mut().for_each(|v| *v = v.max(0.0));
    h
}

/// What a CAM layer adds to its input `x`: the bottleneck after a norm,
/// then the local convolution gated by the context of the whole clip and
/// of its segments.
fn cam_layer(projector: &Projector, layer: &CamLayer, x: &[f32]) -> Vec<f32> {
    let mut h = x.to_vec();
    layer.norm1.apply(&mut h, true);
    let mut h = layer.bottleneck.apply(projector, &h, Walk::padded(0, 0));
    layer.norm2.apply(&mut h, true);
    let y = layer.local.apply(projector, &h, Walk::same(layer.local.taps(), layer.dilation));
    let channels = layer.norm2.scale.len();
    let rows = h.len() / channels;
    // The mean of the clip plus that of each row's segment of 100 frames,
    // the last segment as long as what is left (`ceil_mode`).
    let mut whole = vec![0.0f64; channels];
    for row in h.chunks_exact(channels) {
        whole.iter_mut().zip(row).for_each(|(s, &v)| *s += f64::from(v));
    }
    whole.iter_mut().for_each(|s| *s /= rows as f64);
    let mut context = vec![0.0f32; h.len()];
    for start in (0..rows).step_by(SEGMENT) {
        let end = (start + SEGMENT).min(rows);
        let mut sums = vec![0.0f64; channels];
        for row in h[start * channels..end * channels].chunks_exact(channels) {
            sums.iter_mut().zip(row).for_each(|(s, &v)| *s += f64::from(v));
        }
        for row in context[start * channels..end * channels].chunks_exact_mut(channels) {
            for ((value, sum), mean) in row.iter_mut().zip(&sums).zip(&whole) {
                *value = (mean + sum / (end - start) as f64) as f32;
            }
        }
    }
    let mut gate = layer.context1.apply(projector, &context, Walk::padded(0, 0));
    gate.iter_mut().for_each(|v| *v = v.max(0.0));
    let mut gate = layer.context2.apply(projector, &gate, Walk::padded(0, 0));
    sigmoid(projector, &mut gate);
    y.iter().zip(&gate).map(|(y, g)| y * g).collect()
}

/// The rows of `a`, `wa` wide, with those of `b`, `wb` wide, after each:
/// their channels joined, as `torch.cat(dim=1)` joins them.
fn join(a: &[f32], wa: usize, b: &[f32], wb: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    for (ra, rb) in a.chunks_exact(wa).zip(b.chunks_exact(wb)) {
        out.extend_from_slice(ra);
        out.extend_from_slice(rb);
    }
    out
}

/// The logistic function on every value, on the projector's threads.
fn sigmoid(projector: &Projector, x: &mut [f32]) {
    let len = x.len();
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(len, 64 * 1024, &|range| {
        // SAFETY: the ranges are disjoint and lie inside `x`.
        let values = unsafe { shared.slice(range.start, range.len()) };
        values.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
    });
}

/// Povey's window: a symmetric Hann window to the power 0.85.
fn povey() -> Vec<f32> {
    (0..FRAME)
        .map(|i| {
            let c = (2.0 * std::f64::consts::PI * i as f64 / (FRAME - 1) as f64).cos();
            (0.5 - 0.5 * c).powf(0.85) as f32
        })
        .collect()
}

/// Kaldi's mel banks: 80 triangles on the scale `1127 ln(1 + hz / 700)`,
/// evenly apart from 20 Hz to 8 kHz, over the bins below the highest.
fn kaldi_banks() -> Vec<(usize, Vec<f32>)> {
    let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
    let (low, high) = (mel(20.0), mel(8000.0));
    let delta = (high - low) / (BANDS + 1) as f64;
    let bin_hz = 16_000.0 / FFT as f64;
    (0..BANDS)
        .map(|m| {
            let left = low + m as f64 * delta;
            let (center, right) = (left + delta, left + 2.0 * delta);
            let weight = |i: usize| {
                let f = mel(bin_hz * i as f64);
                if f > left && f < right {
                    let w = match f <= center {
                        true => (f - left) / (center - left),
                        false => (right - f) / (right - center),
                    };
                    w as f32
                } else {
                    0.0
                }
            };
            let bins = 0..FFT / 2;
            let first = bins.clone().find(|&i| weight(i) != 0.0).unwrap_or(0);
            let last = bins.rev().find(|&i| weight(i) != 0.0).unwrap_or(first);
            (first, (first..=last).map(weight).collect())
        })
        .collect()
}
