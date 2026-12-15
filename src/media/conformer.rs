//! NVIDIA's FastConformer, the encoder of sounds of LFM2-Audio (`lfm2a`) and
//! of Nemotron's models (`parakeet`), as llama.cpp's `mtmd` runs it.
//!
//! The sound's spectrogram is NeMo's: 256 samples of silence at each end, a
//! first difference that lifts the highs (pre-emphasis), frames of 512
//! samples weighed by a symmetric Hann window of 400 in their middle, 160
//! apart, the powers summed into 128 bands of Slaney's mel scale, their
//! natural logs, and each band brought to a mean of nothing and a deviation
//! of one over the frames of the sound.
//!
//! A convolution of 3 by 3 and stride 2, then two pairs of a depthwise one
//! of stride 2 and one of 1 by 1, with ReLU after each pair, make a row of
//! every eight frames, and a map makes it the encoder's width. The blocks:
//!
//! ```text
//! x += 0.5 * down(silu(up(norm(x))))
//! x += out(attention(norm(x)))                 every row to every row
//! x += pw2(silu(scale(depthwise(glu(pw1(norm(x)))))))
//! x += 0.5 * down(silu(up(norm(x))))
//! x = norm(x)
//! ```
//!
//! The scores add, to the keys', those of learned maps of sines of the
//! distance between the rows (Transformer-XL's relative positions), each
//! with a learned bias on the queries. The depthwise convolution reads 4
//! rows either side. A layer norm and a GELU network map the rows into the
//! language model's embeddings.
//!
//! Parakeet's files bring their own filters and window, keep the deviations
//! of every frame, have no biases in the blocks, a batch norm of running
//! means and variances, sines and cosines as wide as the encoder, and
//! attention to the 128 rows either side past 8,192 rows. An RMS norm and a
//! network of squared ReLU make its language model's rows.

use std::ops::Range;
use std::sync::Arc;

use super::vision::read_row;
use super::whisper::gelu_exact;
use super::{Kind, Projector, SharedOut, vit};
use crate::audio::mel::{MagnitudeMel, Scale, hann, mel_filters};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media, Norm};

/// The frames of the spectrogram.
const FFT: usize = 512;
const WINDOW: usize = 400;
const HOP: usize = 160;

/// The epsilon of the layer norms.
const EPS: f32 = 1e-5;

/// The width of LFM2-Audio's sines of the distances, which llama.cpp fixes.
const POSITIONS: usize = 512;

/// The rows past which Parakeet attends to a window, and how far either side.
const LOCAL_FROM: usize = 8192;
const LOCAL_REACH: usize = 128;

/// Whose FastConformer it is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flavor {
    Lfm2,
    Parakeet,
}

/// The batch norm after the depthwise convolution.
enum BatchNorm {
    /// Folded into a scale and a shift a channel (LFM2-Audio).
    Folded { scale: Vec<f32>, shift: Vec<f32> },
    /// Running means and deviations, then gains and biases (Parakeet).
    Running {
        mean: Vec<f32>,
        deviation: Vec<f32>,
        gain: Vec<f32>,
        bias: Vec<f32>,
    },
}

/// The network after the encoder.
enum Adapter {
    /// A layer norm, a map, GELU and a map (LFM2-Audio).
    Gelu {
        norm: Norm,
        up: Linear,
        down: Linear,
    },
    /// An RMS norm, a map, squared ReLU and a map (Parakeet).
    ReluSquared {
        gains: Vec<f32>,
        up: Linear,
        down: Linear,
    },
}

/// A depthwise convolution of 3 by 3 with a bias: nine weights a channel,
/// a line of the kernel after another.
struct Depthwise {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

/// Half a feed-forward network.
struct Half {
    norm: Norm,
    up: Linear,
    down: Linear,
}

/// One block.
struct Block {
    first: Half,
    attention_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    /// The queries' biases against the keys and against the distances.
    bias_u: Vec<f32>,
    bias_v: Vec<f32>,
    /// The map of the sines of the distances.
    position: Linear,
    conv_norm: Norm,
    pw1: Linear,
    /// The depthwise kernel: `taps` weights a channel, and its bias.
    depthwise: Vec<f32>,
    depthwise_bias: Option<Vec<f32>>,
    taps: usize,
    batch_norm: BatchNorm,
    pw2: Linear,
    second: Half,
    out_norm: Norm,
}

/// Mel filters: each band's first bin and its weights from there on.
pub(crate) type Filters = Vec<(usize, Vec<f32>)>;

/// The mel filters a file brings, `a.mel_filters`, a band of every bin
/// after another, as the first bin each weighs and its weights from there,
/// and its window, `a.window` (Parakeet's, Nemotron Transcribe's).
pub(crate) fn file_filters(projector: &Projector, bands: usize) -> Result<(Filters, Vec<f32>)> {
    let bins = FFT / 2 + 1;
    let dense = projector.vector("a.mel_filters", bands * bins)?;
    let filters = dense
        .chunks(bins)
        .map(|band| {
            let first = band.iter().position(|&w| w != 0.0).unwrap_or(0);
            let last = band.iter().rposition(|&w| w != 0.0).unwrap_or(first);
            (first, band[first..=last].to_vec())
        })
        .collect();
    Ok((filters, projector.vector("a.window", WINDOW)?))
}

/// The spectrogram of NeMo's that reads with a file's filters and window.
pub(crate) fn nemo_mel(projector: &Projector, bands: usize) -> Result<MagnitudeMel> {
    let (filters, window) = file_filters(projector, bands)?;
    Ok(MagnitudeMel::of_power(
        FFT,
        &window,
        HOP,
        filters,
        5.960_464_5e-8,
    ))
}

/// NeMo's log-mel spectrogram of `samples` at 16 kHz with `mel`'s filters:
/// silence of half a frame at each end, the highs lifted after the first
/// sample (pre-emphasis), and a frame every 160 samples and one more. Band
/// after band, a row of frames each, and the count of frames.
pub(crate) fn nemo_logs(mel: &MagnitudeMel, samples: &[f32]) -> (Vec<f32>, usize) {
    let n = samples.len();
    let pad = FFT / 2;
    let mut padded = vec![0.0f32; n + 2 * pad];
    if let Some(&first) = samples.first() {
        padded[pad] = first;
    }
    for i in 1..n {
        padded[pad + i] = samples[i] - 0.97 * samples[i - 1];
    }
    let frames = n / HOP + 1;
    (mel.frames(&padded, frames), frames)
}

/// The FastConformer of a file.
pub(crate) struct Conformer {
    mel: MagnitudeMel,
    bands: usize,
    /// The first convolution, over one channel, with its bias.
    first: Linear,
    channels: usize,
    /// The two pairs of depthwise and pointwise convolutions.
    pairs: [(Depthwise, Linear); 2],
    input: Linear,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    flavor: Flavor,
    adapter: Adapter,
    /// D1-Omni's residual network after the adapter: a layer norm, a map,
    /// an exact GELU and a map, added to the rows (`d1omni_a`).
    residual: Option<(Norm, Linear, Linear)>,
}

/// D1-Omni reads at most 30 seconds, and at least half a second.
const D1_MOST: usize = 30 * 16_000;
const D1_LEAST: usize = 16_000 / 2;

/// The rows a spectrogram of `frames` frames makes: three halvings.
fn rows_of(frames: usize) -> usize {
    frames.div_ceil(2).div_ceil(2).div_ceil(2)
}

/// How many rows [`Conformer::encode`] makes of `samples` samples: D1-Omni
/// (`d1`) reads a frame for each hop of at most 30 seconds.
pub(crate) fn rows_for(samples: usize, d1: bool) -> usize {
    match d1 {
        true => rows_of(samples.clamp(D1_LEAST, D1_MOST) / HOP),
        false => rows_of(samples / HOP + 1),
    }
}

impl Conformer {
    pub fn bind(projector: &Projector) -> Result<Conformer> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let bands = file.get_usize("clip.audio.num_mel_bins").unwrap_or(128);
        let (width, heads) = (settings.width, settings.heads);
        if heads == 0 || width % heads != 0 || width % 2 != 0 {
            return Err(Error::format("the heads do not divide the width"));
        }
        let flavor = match settings.projector.as_str() {
            "parakeet" => Flavor::Parakeet,
            _ => Flavor::Lfm2,
        };
        // Parakeet's maps in the blocks have no biases, as llama.cpp reads
        // them.
        let map = |name: &str, rows: usize, cols: usize| -> Result<Linear> {
            let mut linear = projector.linear(name, rows, cols)?;
            if flavor == Flavor::Parakeet {
                linear.bias = None;
            }
            Ok(linear)
        };
        let optional = |name: &str| -> Result<Option<Vec<f32>>> {
            match file.tensor(name) {
                Some(_) => Ok(Some(projector.vector(name, width)?)),
                None => Ok(None),
            }
        };
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let channels = file
            .tensor("a.conv1d.0.weight")
            .and_then(|tensor| tensor.dims.get(3).copied())
            .ok_or_else(|| Error::format("missing tensor: a.conv1d.0.weight"))?;
        let mut first = vit::matrix_of(projector, "a.conv1d.0.weight", channels)?;
        if first.matrix.cols != 9 {
            return Err(Error::format("the first convolution is not 3 by 3"));
        }
        first.bias = Some(projector.vector("a.conv1d.0.bias", channels)?);
        let depthwise = |index: usize| -> Result<Depthwise> {
            let name = format!("a.conv1d.{index}.weight");
            let matrix = vit::matrix_of(projector, &name, channels)?.matrix;
            if matrix.cols != 9 {
                return Err(Error::format(format!("{name} is not 3 by 3")));
            }
            let mut weights = vec![0.0f32; channels * 9];
            for (channel, row) in weights.chunks_mut(9).enumerate() {
                read_row(file.mapping(), &matrix, channel, row);
            }
            Ok(Depthwise {
                weights,
                bias: projector.vector(&format!("a.conv1d.{index}.bias"), channels)?,
            })
        };
        let pointwise = |index: usize| -> Result<Linear> {
            let name = format!("a.conv1d.{index}.weight");
            let mut map = vit::matrix_of(projector, &name, channels)?;
            map.bias = Some(projector.vector(&format!("a.conv1d.{index}.bias"), channels)?);
            Ok(map)
        };
        let pairs = [
            (depthwise(2)?, pointwise(3)?),
            (depthwise(5)?, pointwise(6)?),
        ];
        let freq = bands.div_ceil(2).div_ceil(2).div_ceil(2);
        let input = projector.linear("a.pre_encode.out", width, freq * channels)?;
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            let half = |suffix: &str| -> Result<Half> {
                let up = name(&format!("ffn_up{suffix}"));
                let n_ff = rows(&format!("{up}.weight"))?;
                Ok(Half {
                    norm: projector.norm(&name(&format!("ffn_norm{suffix}")), width)?,
                    up: map(&up, n_ff, width)?,
                    down: map(&name(&format!("ffn_down{suffix}")), width, n_ff)?,
                })
            };
            let dw_name = name("conv_dw.weight");
            let taps = file
                .tensor(&dw_name)
                .and_then(|tensor| tensor.dims.first().copied())
                .ok_or_else(|| Error::format(format!("missing tensor: {dw_name}")))?;
            let matrix = vit::matrix_of(projector, &dw_name, width)?.matrix;
            let mut kernel = vec![0.0f32; width * taps];
            for (channel, row) in kernel.chunks_mut(taps).enumerate() {
                read_row(file.mapping(), &matrix, channel, row);
            }
            let batch_norm = match flavor {
                Flavor::Lfm2 => BatchNorm::Folded {
                    scale: projector.vector(&name("conv_norm.weight"), width)?,
                    shift: projector.vector(&name("conv_norm.bias"), width)?,
                },
                Flavor::Parakeet => BatchNorm::Running {
                    mean: projector.vector(&name("conv_norm_mean"), width)?,
                    deviation: projector
                        .vector(&name("conv_norm_var"), width)?
                        .iter()
                        .map(|variance| variance.sqrt())
                        .collect(),
                    gain: projector.vector(&name("conv_norm.weight"), width)?,
                    bias: projector.vector(&name("conv_norm.bias"), width)?,
                },
            };
            let positions = match flavor {
                Flavor::Lfm2 => POSITIONS,
                Flavor::Parakeet => width,
            };
            blocks.push(Block {
                first: half("")?,
                attention_norm: projector.norm(&name("ln1"), width)?,
                q: map(&name("attn_q"), width, width)?,
                k: map(&name("attn_k"), width, width)?,
                v: map(&name("attn_v"), width, width)?,
                out: map(&name("attn_out"), width, width)?,
                bias_u: projector.vector(&name("pos_bias_u"), width)?,
                bias_v: projector.vector(&name("pos_bias_v"), width)?,
                position: projector.linear(&name("linear_pos"), width, positions)?,
                conv_norm: projector.norm(&name("norm_conv"), width)?,
                pw1: map(&name("conv_pw1"), 2 * width, width)?,
                depthwise: kernel,
                depthwise_bias: optional(&name("conv_dw.bias"))?,
                taps,
                batch_norm,
                pw2: map(&name("conv_pw2"), width, width)?,
                second: half("_1")?,
                out_norm: projector.norm(&name("ln2"), width)?,
            });
        }
        let hidden = rows("mm.a.mlp.1.weight")?;
        let (filters, window, adapter) = match flavor {
            Flavor::Lfm2 => {
                let output = rows("mm.a.mlp.3.weight")?;
                let adapter = Adapter::Gelu {
                    norm: projector.norm("mm.a.mlp.0", width)?,
                    up: projector.linear("mm.a.mlp.1", hidden, width)?,
                    down: projector.linear("mm.a.mlp.3", output, hidden)?,
                };
                let filters = mel_filters(bands, FFT, 16_000, Scale::Slaney, true);
                (filters, hann(WINDOW, false), adapter)
            }
            Flavor::Parakeet => {
                let output = rows("mm.a.mlp.2.weight")?;
                let adapter = Adapter::ReluSquared {
                    gains: projector.vector("mm.a.norm_pre.weight", width)?,
                    up: map("mm.a.mlp.1", hidden, width)?,
                    down: map("mm.a.mlp.2", output, hidden)?,
                };
                let (filters, window) = file_filters(projector, bands)?;
                (filters, window, adapter)
            }
        };
        let residual = match settings.projector == "d1omni_a" {
            true => {
                let output = rows("mm.a.mlp.3.weight")?;
                let inner = rows("mm.a.mlp.5.weight")?;
                Some((
                    projector.norm("mm.a.mlp.4", output)?,
                    projector.linear("mm.a.mlp.5", inner, output)?,
                    projector.linear("mm.a.mlp.6", output, inner)?,
                ))
            }
            false => None,
        };
        Ok(Conformer {
            residual,
            mel: MagnitudeMel::of_power(FFT, &window, HOP, filters, 5.960_464_5e-8),
            bands,
            first,
            channels,
            pairs,
            input,
            blocks,
            width,
            heads,
            flavor,
            adapter,
        })
    }

    /// The width of the rows it makes.
    pub fn output(&self) -> usize {
        match &self.adapter {
            Adapter::Gelu { down, .. } | Adapter::ReluSquared { down, .. } => down.rows,
        }
    }

    /// The media of a sound at 16 kHz: all of it at once.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        // D1-Omni cuts the sound at 30 seconds and pads it to half a second.
        let padded_sound;
        let samples = match self.residual.is_some() {
            true => {
                let mut sound = samples[..samples.len().min(D1_MOST)].to_vec();
                sound.resize(sound.len().max(D1_LEAST), 0.0);
                padded_sound = sound;
                &padded_sound[..]
            }
            false => samples,
        };
        let n = samples.len();
        let kept = n / HOP;
        if kept < 2 {
            return Err(Error::invalid("the sound is too short to hear"));
        }
        let (mut mel, frames) = nemo_logs(&self.mel, samples);
        // Each band to a mean of nothing and a deviation of one over the
        // frames of the sound, and nothing after them, where Parakeet keeps
        // the frames after them as they come out.
        for band in mel.chunks_mut(frames) {
            let mean = band[..kept].iter().map(|&v| f64::from(v)).sum::<f64>() / kept as f64;
            let var = band[..kept]
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / (kept - 1) as f64;
            let deviation = var.sqrt() + 1e-5;
            for (index, value) in band.iter_mut().enumerate() {
                *value = match index < kept || self.flavor == Flavor::Parakeet {
                    true => ((f64::from(*value) - mean) / deviation) as f32,
                    false => 0.0,
                };
            }
        }
        // D1-Omni reads a frame for each hop, without the last one of the
        // centered padding (NeMo's sequence length).
        let (mel, frames) = match self.residual.is_some() && frames > kept {
            true => {
                let trimmed: Vec<f32> = mel
                    .chunks(frames)
                    .flat_map(|band| band[..kept].iter().copied())
                    .collect();
                (trimmed, kept)
            }
            false => (mel, frames),
        };
        let rows = self.rows(projector, &mel, frames);
        Ok(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?))
    }

    /// The rows of a spectrogram of `frames` frames, band after band.
    fn rows(&self, projector: &Projector, mel: &[f32], frames: usize) -> Vec<f32> {
        let c = self.channels;
        // Frames as lines of bands, one channel, into the first convolution.
        let (time, freq) = (frames, self.bands);
        let (out_time, out_freq) = ((time - 1) / 2 + 1, (freq - 1) / 2 + 1);
        let mut patches = vec![0.0f32; out_time * out_freq * 9];
        for ot in 0..out_time {
            for of in 0..out_freq {
                let row = &mut patches[(ot * out_freq + of) * 9..][..9];
                for kt in 0..3 {
                    let t = (2 * ot + kt).wrapping_sub(1);
                    if t >= time {
                        continue;
                    }
                    for kf in 0..3 {
                        let f = (2 * of + kf).wrapping_sub(1);
                        if f < freq {
                            row[kt * 3 + kf] = mel[f * frames + t];
                        }
                    }
                }
            }
        }
        let mut x = vec![0.0f32; out_time * out_freq * c];
        vit::multiply(projector, &patches, 9, &mut [(&self.first, &mut x)]);
        x.iter_mut().for_each(|value| *value = value.max(0.0));
        let (mut time, mut freq) = (out_time, out_freq);
        for (dw, pw) in &self.pairs {
            let (t2, f2) = ((time - 1) / 2 + 1, (freq - 1) / 2 + 1);
            let mut y = vec![0.0f32; t2 * f2 * c];
            for ot in 0..t2 {
                for of in 0..f2 {
                    let out = &mut y[(ot * f2 + of) * c..][..c];
                    out.copy_from_slice(&dw.bias);
                    for kt in 0..3 {
                        let t = (2 * ot + kt).wrapping_sub(1);
                        if t >= time {
                            continue;
                        }
                        for kf in 0..3 {
                            let f = (2 * of + kf).wrapping_sub(1);
                            if f >= freq {
                                continue;
                            }
                            let input = &x[(t * freq + f) * c..][..c];
                            let tap = kt * 3 + kf;
                            for (channel, (out, value)) in out.iter_mut().zip(input).enumerate() {
                                *out += dw.weights[channel * 9 + tap] * value;
                            }
                        }
                    }
                }
            }
            let mut z = vec![0.0f32; t2 * f2 * c];
            vit::multiply(projector, &y, c, &mut [(pw, &mut z)]);
            z.iter_mut().for_each(|value| *value = value.max(0.0));
            (x, time, freq) = (z, t2, f2);
        }
        // Each row: the bands of a channel, channel after channel.
        let features = freq * c;
        let mut flat = vec![0.0f32; time * features];
        for t in 0..time {
            for f in 0..freq {
                for channel in 0..c {
                    flat[t * features + channel * freq + f] = x[(t * freq + f) * c + channel];
                }
            }
        }
        let d = self.width;
        let n = time;
        let mut h = vec![0.0f32; n * d];
        vit::multiply(projector, &flat, features, &mut [(&self.input, &mut h)]);
        // Parakeet attends to a window of rows either side of each past
        // 8,192 rows, and to every row before.
        let reach = match self.flavor == Flavor::Parakeet && n > LOCAL_FROM {
            true => LOCAL_REACH,
            false => n - 1,
        };
        let sines = sines(self.flavor, reach, self.width);
        for block in &self.blocks {
            self.half(projector, &block.first, &mut h);
            self.attend(projector, block, &sines, reach, &mut h, n);
            self.convolve(projector, block, &mut h, n);
            self.half(projector, &block.second, &mut h);
            let input = h.clone();
            vit::layer_norm_rows(projector, &input, &block.out_norm, EPS, &mut h);
        }
        let (normed, up_map, down_map) = match &self.adapter {
            Adapter::Gelu { norm, up, down } => {
                let mut normed = vec![0.0f32; h.len()];
                vit::layer_norm_rows(projector, &h, norm, EPS, &mut normed);
                (normed, up, down)
            }
            Adapter::ReluSquared { gains, up, down } => {
                let mut normed = h;
                for row in normed.chunks_mut(d) {
                    vit::rms_norm(row, gains, 1e-6);
                }
                (normed, up, down)
            }
        };
        let hidden = up_map.rows;
        let mut up = vec![0.0f32; n * hidden];
        vit::multiply(projector, &normed, d, &mut [(up_map, &mut up)]);
        match self.adapter {
            Adapter::Gelu { .. } => up.iter_mut().for_each(|value| *value = gelu_exact(*value)),
            Adapter::ReluSquared { .. } => up.iter_mut().for_each(|value| {
                let relu = value.max(0.0);
                *value = relu * relu;
            }),
        }
        let mut out = vec![0.0f32; n * down_map.rows];
        vit::multiply(projector, &up, hidden, &mut [(down_map, &mut out)]);
        if let Some((norm, up_map, down_map)) = &self.residual {
            let width = down_map.rows;
            let mut normed = vec![0.0f32; out.len()];
            vit::layer_norm_rows(projector, &out, norm, EPS, &mut normed);
            let inner = up_map.rows;
            let mut h = vec![0.0f32; n * inner];
            vit::multiply(projector, &normed, width, &mut [(up_map, &mut h)]);
            h.iter_mut().for_each(|value| *value = gelu_exact(*value));
            let mut added = vec![0.0f32; n * width];
            vit::multiply(projector, &h, inner, &mut [(down_map, &mut added)]);
            vit::add(&mut out, &added);
        }
        out
    }

    /// Half a network, added at half its weight.
    fn half(&self, projector: &Projector, net: &Half, x: &mut [f32]) {
        let d = self.width;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, x, &net.norm, EPS, &mut normed);
        let n = x.len() / d;
        let n_ff = net.up.rows;
        let mut up = vec![0.0f32; n * n_ff];
        vit::multiply(projector, &normed, d, &mut [(&net.up, &mut up)]);
        up.iter_mut()
            .for_each(|value| *value = *value / (1.0 + (-*value).exp()));
        let mut down = vec![0.0f32; n * d];
        vit::multiply(projector, &up, n_ff, &mut [(&net.down, &mut down)]);
        x.iter_mut().zip(&down).for_each(|(x, y)| *x += 0.5 * y);
    }

    /// Attention of every row to every row, with relative positions.
    fn attend(
        &self,
        projector: &Projector,
        block: &Block,
        sines: &[f32],
        reach: usize,
        x: &mut [f32],
        n: usize,
    ) {
        let d = self.width;
        let heads = self.heads;
        let head_dim = d / heads;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, x, &block.attention_norm, EPS, &mut normed);
        let (mut q, mut k, mut v) = (
            vec![0.0f32; n * d],
            vec![0.0f32; n * d],
            vec![0.0f32; n * d],
        );
        vit::multiply(
            projector,
            &normed,
            d,
            &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
        );
        // The keys of the distances: row `r` for a distance of `reach - r`.
        let distances = 2 * reach + 1;
        let positions = block.position.matrix.cols;
        let mut p = vec![0.0f32; distances * d];
        vit::multiply(
            projector,
            sines,
            positions,
            &mut [(&block.position, &mut p)],
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; n * d];
        let out = SharedOut(attended.as_mut_ptr());
        projector
            .pool()
            .ranges(n * heads, 8, &|range: Range<usize>| {
                let mut scores = vec![0.0f32; n];
                let (mut with_u, mut with_v) = (vec![0.0f32; head_dim], vec![0.0f32; head_dim]);
                for item in range {
                    let (query, head) = (item / heads, item % heads);
                    let at = head * head_dim;
                    let qh = &q[query * d + at..][..head_dim];
                    for i in 0..head_dim {
                        with_u[i] = qh[i] + block.bias_u[at + i];
                        with_v[i] = qh[i] + block.bias_v[at + i];
                    }
                    let keys = query.saturating_sub(reach)..(query + reach + 1).min(n);
                    let scores = &mut scores[..keys.len()];
                    let mut top = f32::NEG_INFINITY;
                    for (score, key) in scores.iter_mut().zip(keys.clone()) {
                        let kh = &k[key * d + at..][..head_dim];
                        let ph = &p[(reach + key - query) * d + at..][..head_dim];
                        let ac: f32 = with_u.iter().zip(kh).map(|(a, b)| a * b).sum();
                        let bd: f32 = with_v.iter().zip(ph).map(|(a, b)| a * b).sum();
                        *score = (ac + bd) * scale;
                        top = top.max(*score);
                    }
                    let mut sum = 0.0f32;
                    for score in scores.iter_mut() {
                        *score = (*score - top).exp();
                        sum += *score;
                    }
                    // SAFETY: each query's head is written by one thread.
                    let row = unsafe { out.slice(query * d + at, head_dim) };
                    for (&score, key) in scores.iter().zip(keys) {
                        let weight = score / sum;
                        let vh = &v[key * d + at..][..head_dim];
                        row.iter_mut()
                            .zip(vh)
                            .for_each(|(out, v)| *out += weight * v);
                    }
                }
            });
        let mut o = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(&block.out, &mut o)]);
        vit::add(x, &o);
    }

    /// The convolution module.
    fn convolve(&self, projector: &Projector, block: &Block, x: &mut [f32], n: usize) {
        let d = self.width;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, x, &block.conv_norm, EPS, &mut normed);
        let mut doubled = vec![0.0f32; n * 2 * d];
        vit::multiply(projector, &normed, d, &mut [(&block.pw1, &mut doubled)]);
        let mut glu = vec![0.0f32; n * d];
        for (out, row) in glu.chunks_mut(d).zip(doubled.chunks(2 * d)) {
            let (value, gate) = row.split_at(d);
            for ((out, value), gate) in out.iter_mut().zip(value).zip(gate) {
                *out = value * (1.0 / (1.0 + (-gate).exp()));
            }
        }
        // Each channel over the rows either side of each, zeros past the ends.
        let taps = block.taps;
        let reach = taps / 2;
        let mut y = vec![0.0f32; n * d];
        for t in 0..n {
            for c in 0..d {
                let kernel = &block.depthwise[c * taps..(c + 1) * taps];
                let mut sum = 0.0f32;
                for (tap, weight) in kernel.iter().enumerate() {
                    let at = (t + tap).wrapping_sub(reach);
                    if at < n {
                        sum += weight * glu[at * d + c];
                    }
                }
                let sum = sum + block.depthwise_bias.as_ref().map_or(0.0, |bias| bias[c]);
                let value = match &block.batch_norm {
                    BatchNorm::Folded { scale, shift } => sum * scale[c] + shift[c],
                    BatchNorm::Running {
                        mean,
                        deviation,
                        gain,
                        bias,
                    } => (sum - mean[c]) / deviation[c] * gain[c] + bias[c],
                };
                y[t * d + c] = value / (1.0 + (-value).exp());
            }
        }
        let mut out = vec![0.0f32; n * d];
        vit::multiply(projector, &y, d, &mut [(&block.pw2, &mut out)]);
        vit::add(x, &out);
    }
}

/// The sines and cosines of the distances `reach` down to `-reach`, pairs of
/// a sine and a cosine, as llama.cpp computes them: for LFM2-Audio a row of
/// 512, in double precision until the angle, and for Parakeet a row of the
/// encoder's `width`, in single precision.
fn sines(flavor: Flavor, reach: usize, width: usize) -> Vec<f32> {
    let rows = 2 * reach + 1;
    match flavor {
        Flavor::Lfm2 => {
            let half = POSITIONS / 2;
            let step = -(10_000f64.ln() / POSITIONS as f32 as f64);
            let frequencies: Vec<f64> = (0..half)
                .map(|i| (step * f64::from(2.0f32 * i as f32)).exp())
                .collect();
            let mut out = vec![0.0f32; rows * POSITIONS];
            for (row, values) in out.chunks_mut(POSITIONS).enumerate() {
                let distance = reach as f64 - row as f64;
                for (i, frequency) in frequencies.iter().enumerate() {
                    let angle = (distance * frequency) as f32;
                    values[2 * i] = angle.sin();
                    values[2 * i + 1] = angle.cos();
                }
            }
            out
        }
        Flavor::Parakeet => {
            let half = width / 2;
            let log = 10_000f32.ln();
            let frequencies: Vec<f32> = (0..half)
                .map(|k| (-((2 * k) as f32 * log / width as f32)).exp())
                .collect();
            let mut out = vec![0.0f32; rows * width];
            for (row, values) in out.chunks_mut(width).enumerate() {
                let distance = reach as f32 - row as f32;
                for (i, frequency) in frequencies.iter().enumerate() {
                    let angle = frequency * distance;
                    values[2 * i] = angle.sin();
                    values[2 * i + 1] = angle.cos();
                }
            }
            out
        }
    }
}
