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

use std::sync::Arc;

use super::conformers::{Described, Heard, OnCard};
use super::convolve::{Depthwise, Subsampling, Walk};
use super::vit::{self, Activation};
use super::{Kind, Projector};
use crate::audio::mel::{MagnitudeMel, Scale, hann, mel_filters};
use crate::error::{Error, Result};
use crate::model::{
    self, BlockWeights, BlocksShape, ConformerWeights, ConvolutionWeights, DistanceRows, Distances,
    EndWeights, Given, HalfWeights, Layout, Linear, Media, Norm, RowNorm, Scaled, Sines, Turns,
};
use crate::threads::ThreadPool;

/// The frames of the spectrogram.
const FFT: usize = 512;
const WINDOW: usize = 400;
const HOP: usize = 160;

/// The epsilon of the layer norms, and that of the RMS norm of Parakeet's adapter.
const EPS: f32 = 1e-5;
const ADAPTER_EPS: f32 = 1e-6;

/// The width of LFM2-Audio's sines of the distances, which llama.cpp fixes.
const POSITIONS: usize = 512;

/// The rows past which Parakeet attends to a window, and how far either side.
const LOCAL_FROM: usize = if cfg!(test) { 256 } else { 8192 };
const LOCAL_REACH: usize = if cfg!(test) { 40 } else { 128 };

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

impl BatchNorm {
    /// What it multiplies each channel by, and what it adds then.
    fn folded(&self) -> (Vec<f32>, Vec<f32>) {
        match self {
            BatchNorm::Folded { scale, shift } => (scale.clone(), shift.clone()),
            BatchNorm::Running {
                mean,
                deviation,
                gain,
                bias,
            } => {
                let scale = gain.iter().zip(deviation).map(|(gain, by)| gain / by);
                let scale: Vec<f32> = scale.collect();
                let shift = scale.iter().zip(mean).zip(bias);
                let shift = shift.map(|((scale, mean), bias)| bias - mean * scale);
                (scale.clone(), shift.collect())
            }
        }
    }

    /// The norm of a row, a value for each channel.
    fn apply(&self, row: &mut [f32]) {
        match self {
            BatchNorm::Folded { scale, shift } => {
                for ((value, scale), shift) in row.iter_mut().zip(scale).zip(shift) {
                    *value = *value * scale + shift;
                }
            }
            BatchNorm::Running {
                mean,
                deviation,
                gain,
                bias,
            } => {
                let learned = mean.iter().zip(deviation).zip(gain.iter().zip(bias));
                for (value, ((mean, deviation), (gain, bias))) in row.iter_mut().zip(learned) {
                    *value = (*value - mean) / deviation * gain + bias;
                }
            }
        }
    }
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
        norm: Norm,
        up: Linear,
        down: Linear,
    },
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
    depthwise: Depthwise,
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
pub(crate) fn nemo_logs(
    mel: &MagnitudeMel,
    samples: &[f32],
    pool: &ThreadPool,
) -> (Vec<f32>, usize) {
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
    (mel.frames(&padded, frames, pool), frames)
}

/// Brings each band of `mel`, `frames` frames in a row, to a mean of nothing
/// and a deviation of one over its first `kept` frames.
pub(crate) fn even_bands(mel: &mut [f32], frames: usize, kept: usize) {
    for band in mel.chunks_mut(frames) {
        let values = || band[..kept].iter().map(|&value| f64::from(value));
        let mean = values().sum::<f64>() / kept as f64;
        let var = values().map(|v| (v - mean).powi(2)).sum::<f64>() / (kept - 1) as f64;
        let deviation = var.sqrt() + 1e-5;
        for value in band {
            *value = ((f64::from(*value) - mean) / deviation) as f32;
        }
    }
}

/// The first `kept` frames of `mel`, `frames` frames of each band in a row, as
/// lines of bands.
pub(crate) fn lines_of_bands(mel: &[f32], frames: usize, kept: usize) -> Vec<f32> {
    let bands = mel.len() / frames;
    let mut lines = vec![0.0f32; kept * bands];
    for (band, logs) in mel.chunks(frames).enumerate() {
        let places = lines[band..].iter_mut().step_by(bands);
        places.zip(logs).for_each(|(to, &value)| *to = value);
    }
    lines
}

/// The FastConformer of a file.
pub(crate) struct Conformer {
    mel: MagnitudeMel,
    bands: usize,
    subsampling: Subsampling,
    input: Linear,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    flavor: Flavor,
    adapter: Adapter,
    /// D1-Omni's residual network after the adapter: a layer norm, a map,
    /// an exact GELU and a map, added to the rows (`d1omni_a`).
    residual: Option<(Norm, Linear, Linear)>,
    /// The blocks and the adapter on a graphics card.
    card: OnCard,
}

/// D1-Omni reads at most 30 seconds, and at least half a second.
const D1_MOST: usize = 30 * 16_000;
const D1_LEAST: usize = 16_000 / 2;

/// The rows a spectrogram of `frames` frames makes: three halvings.
pub(crate) fn rows_of(frames: usize) -> usize {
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
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let subsampling = Subsampling::bind(projector)?;
        let channels = subsampling.channels();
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
            let taps = file
                .tensor(&name("conv_dw.weight"))
                .map(|tensor| tensor.cols())
                .ok_or_else(|| Error::format(format!("block {index} has no convolution")))?;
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
                depthwise: Depthwise::bind(projector, &name("conv_dw"), width, (taps, 1))?,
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
                    norm: Norm {
                        gain: projector.vector("mm.a.norm_pre.weight", width)?,
                        bias: Vec::new(),
                    },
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
            subsampling,
            input,
            blocks,
            width,
            heads,
            flavor,
            adapter,
            card: OnCard::default(),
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
        let (mut mel, frames) = nemo_logs(&self.mel, samples, projector.pool());
        // There is nothing after the frames of the sound, where Parakeet keeps
        // the ones after them as they come out.
        even_bands(&mut mel, frames, kept);
        if self.flavor != Flavor::Parakeet {
            let bands = mel.chunks_mut(frames);
            bands.for_each(|band| band[kept..].fill(0.0));
        }
        // D1-Omni reads a frame for each hop, without the last one of the
        // centered padding (NeMo's sequence length).
        let read = if self.residual.is_some() {
            kept
        } else {
            frames
        };
        let lines = lines_of_bands(&mel, frames, read);
        let rows = self.rows(projector, &lines, read);
        Ok(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?))
    }

    /// The rows of a spectrogram of `frames` frames, each a line of bands.
    fn rows(&self, projector: &Projector, lines: &[f32], frames: usize) -> Vec<f32> {
        let n = rows_of(frames);
        // Parakeet attends to a window of rows either side of each past
        // 8,192 rows, and to every row before.
        let reach = match self.flavor == Flavor::Parakeet && n > LOCAL_FROM {
            true => LOCAL_REACH,
            false => n - 1,
        };
        let sees = |row: usize| row.saturating_sub(reach)..(row + reach + 1).min(n);
        let heard = Heard {
            given: Given::Lines(lines),
            rows: n,
            angles: &[],
            sees: &sees,
        };
        let on_card = || Some(self.described());
        let made = self.card.run_to_ends(projector, &heard, &on_card);
        let mut out = match made.and_then(|mut made| made.pop()) {
            Some(out) => out,
            None => {
                let sides = (self.bands, frames);
                let (h, _) =
                    self.subsampling
                        .rows(projector, lines, sides, Activation::Relu, &self.input);
                self.run(projector, h, reach)
            }
        };
        if let Some((norm, up_map, down_map)) = &self.residual {
            let width = down_map.rows;
            let mut normed = vec![0.0f32; out.len()];
            vit::layer_norm_rows(projector, &out, norm, EPS, &mut normed);
            let inner = up_map.rows;
            let mut h = vec![0.0f32; n * inner];
            vit::multiply(projector, &normed, width, &mut [(up_map, &mut h)]);
            vit::activate(projector, Activation::GeluErf, &mut h);
            let mut added = vec![0.0f32; n * width];
            vit::multiply(projector, &h, inner, &mut [(down_map, &mut added)]);
            vit::add(&mut out, &added);
        }
        out
    }

    /// The convolutions, the blocks and the adapter as a graphics card takes them.
    fn described(&self) -> Described<'_> {
        let (width, head_dim) = (self.width, self.width / self.heads);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let sines = match self.flavor {
            Flavor::Lfm2 => Sines {
                width: POSITIONS,
                rows: |reach, _| sines_of(Flavor::Lfm2, reach, POSITIONS),
            },
            Flavor::Parakeet => Sines {
                width,
                rows: |reach, width| sines_of(Flavor::Parakeet, reach, width),
            },
        };
        fn half(half: &Half) -> HalfWeights<'_> {
            HalfWeights {
                norm: &half.norm,
                gate: None,
                up: &half.up,
                down: &half.down,
                after: Some(Scaled::Times(0.5)),
                limits: None,
            }
        }
        let blocks = self.blocks.iter().map(|block| {
            let scaled = |bias: &[f32]| bias.iter().map(|bias| bias * scale).collect();
            let even = || vec![scale; width];
            let (by, shift) = block.batch_norm.folded();
            let (taps, bias) = block.depthwise.scaled(&by, &shift);
            let second = half(&block.second);
            BlockWeights {
                norms: [Some(&block.attention_norm), Some(second.norm)],
                q: &block.q,
                k: &block.k,
                v: &block.v,
                out: &block.out,
                qk_gains: [None, None],
                up: second.up,
                gate: None,
                down: second.down,
                after: [None, second.after],
                limits: None,
                conformer: Some(ConformerWeights {
                    first: half(&block.first),
                    distances: Some(Distances {
                        meets: [even(), scaled(&block.bias_u), even(), scaled(&block.bias_v)],
                        rows: DistanceRows::Mapped(&block.position),
                        cap: None,
                    }),
                    convolution: ConvolutionWeights {
                        norm: &block.conv_norm,
                        gated: &block.pw1,
                        taps,
                        before: block.depthwise.across() / 2,
                        bias: Some(bias),
                        normed: None,
                        out: &block.pw2,
                        after: None,
                        limits: None,
                    },
                    last: Some(&block.out_norm),
                }),
            }
        });
        let (norm, maps, activation) = match &self.adapter {
            Adapter::Gelu { norm, up, down } => {
                let norm = RowNorm {
                    norm,
                    rms: false,
                    eps: EPS,
                };
                (norm, [up, down], model::Activation::GeluExact)
            }
            Adapter::ReluSquared { norm, up, down } => {
                let norm = RowNorm {
                    norm,
                    rms: true,
                    eps: ADAPTER_EPS,
                };
                (norm, [up, down], model::Activation::ReluSquared)
            }
        };
        Described {
            shape: BlocksShape {
                width,
                heads: self.heads,
                kv_heads: self.heads,
                head_dim,
                layer_norm: true,
                eps: EPS,
                value_norm: false,
                score_scale: scale,
                alibi: 0.0,
                norms_stay: false,
                activation: model::Activation::Silu,
                sines: Some(sines),
            },
            turns: Turns::None,
            front: Some(self.subsampling.described(
                self.bands,
                model::Activation::Relu,
                &self.input,
            )),
            blocks: blocks.collect(),
            ends: vec![EndWeights {
                block: self.blocks.len() - 1,
                averaged: 1,
                each: Some(norm),
                joined: 1,
                interleaved: false,
                whole: None,
                maps: vec![(maps[0], Some(activation)), (maps[1], None)],
            }],
        }
    }

    /// The blocks and the adapter on the CPU. Each row attends to those up to `reach` rows
    /// before and after it.
    fn run(&self, projector: &Projector, mut h: Vec<f32>, reach: usize) -> Vec<f32> {
        let d = self.width;
        let n = h.len() / d;
        let sines = sines(projector, self.flavor, reach, self.width);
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
            Adapter::ReluSquared { norm, up, down } => {
                let mut normed = h;
                vit::rms_norm_rows(projector, &mut normed, d, Some(&norm.gain), ADAPTER_EPS);
                (normed, up, down)
            }
        };
        let hidden = up_map.rows;
        let mut up = vec![0.0f32; n * hidden];
        vit::multiply(projector, &normed, d, &mut [(up_map, &mut up)]);
        match self.adapter {
            Adapter::Gelu { .. } => vit::activate(projector, Activation::GeluErf, &mut up),
            Adapter::ReluSquared { .. } => up.iter_mut().for_each(|value| {
                let relu = value.max(0.0);
                *value = relu * relu;
            }),
        }
        let mut out = vec![0.0f32; n * down_map.rows];
        vit::multiply(projector, &up, hidden, &mut [(down_map, &mut out)]);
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
        vit::activate(projector, Activation::Silu, &mut up);
        let mut down = vec![0.0f32; n * d];
        vit::multiply(projector, &up, n_ff, &mut [(&net.down, &mut down)]);
        vit::add_scaled(projector, x, &down, 0.5);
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
        // The keys of the distances of each head together, for a query to
        // meet those of the rows it sees in a line.
        let mut far = vec![0.0f32; distances * d];
        vit::in_pieces(projector, &mut far, distances * head_dim, &|head, far| {
            for (key, row) in far.chunks_exact_mut(head_dim).zip(p.chunks_exact(d)) {
                key.copy_from_slice(&row[head * head_dim..][..head_dim]);
            }
        });
        // The queries with their bias against the distances, and against the
        // keys.
        let mut with_v = q.clone();
        for (rows, bias) in [(&mut q, &block.bias_u), (&mut with_v, &block.bias_v)] {
            vit::in_pieces(projector, rows, d, &|_, row| vit::add(row, bias));
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let kernels = projector.kernels();
        let near = |head: usize, query: usize, key: usize, scores: &mut [f32]| {
            let first = head * distances + reach + key - query;
            let seen = scores.len();
            let keys = &far[first * head_dim..(first + seen) * head_dim];
            let query = &with_v[query * d + head * head_dim..][..head_dim];
            let mut more = vec![0.0f32; seen];
            kernels.dot_rows(query, keys, head_dim, &mut more, seen);
            let sums = scores.iter_mut().zip(&more);
            sums.for_each(|(score, more)| *score += scale * more);
        };
        let mut attended = vec![0.0f32; n * d];
        vit::attend_band(
            projector,
            &q,
            &k,
            &v,
            (heads, n),
            (reach, reach),
            scale,
            Some(&near),
            &mut attended,
        );
        let mut o = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(&block.out, &mut o)]);
        vit::add_all(projector, x, &o);
    }

    /// The convolution module.
    fn convolve(&self, projector: &Projector, block: &Block, x: &mut [f32], n: usize) {
        let d = self.width;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, x, &block.conv_norm, EPS, &mut normed);
        let mut doubled = vec![0.0f32; n * 2 * d];
        vit::multiply(projector, &normed, d, &mut [(&block.pw1, &mut doubled)]);
        let gated = vit::glu(projector, &doubled, d);
        // Each channel over the rows either side of each, zeros past the
        // ends.
        let walk = Walk::over_time(n, block.depthwise.across() / 2);
        let mut y = block.depthwise.apply(projector, &gated, (n, 1), walk);
        let kernels = projector.kernels();
        vit::in_pieces(projector, &mut y, d, &|_, row| {
            block.batch_norm.apply(row);
            Activation::Silu.apply(kernels, row);
        });
        let mut out = vec![0.0f32; n * d];
        vit::multiply(projector, &y, d, &mut [(&block.pw2, &mut out)]);
        vit::add_all(projector, x, &out);
    }
}

/// The sines and cosines of the distances `reach` down to `-reach`, pairs of
/// a sine and a cosine, as llama.cpp computes them: for LFM2-Audio a row of
/// 512, in double precision until the angle, and for Parakeet a row of the
/// encoder's `width`, in single precision.
fn sines(projector: &Projector, flavor: Flavor, reach: usize, width: usize) -> Vec<f32> {
    let width = match flavor {
        Flavor::Lfm2 => POSITIONS,
        Flavor::Parakeet => width,
    };
    let mut out = vec![0.0f32; (2 * reach + 1) * width];
    let rows = SineRows::new(flavor, reach, width);
    vit::in_pieces(projector, &mut out, width, &|index, values| {
        rows.write(index, values);
    });
    out
}

/// The same without threads.
fn sines_of(flavor: Flavor, reach: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; (2 * reach + 1) * width];
    let rows = SineRows::new(flavor, reach, width);
    for (index, values) in out.chunks_exact_mut(width).enumerate() {
        rows.write(index, values);
    }
    out
}

/// What writes those rows.
struct SineRows {
    flavor: Flavor,
    reach: usize,
    /// That of each pair. Parakeet's were rounded to single precision.
    frequencies: Vec<f64>,
}

impl SineRows {
    fn new(flavor: Flavor, reach: usize, width: usize) -> SineRows {
        let step = -(10_000f64.ln() / width as f32 as f64);
        let log = 10_000f32.ln();
        let frequency = |pair: usize| match flavor {
            Flavor::Lfm2 => (step * f64::from(2.0f32 * pair as f32)).exp(),
            Flavor::Parakeet => f64::from((-((2 * pair) as f32 * log / width as f32)).exp()),
        };
        SineRows {
            flavor,
            reach,
            frequencies: (0..width / 2).map(frequency).collect(),
        }
    }

    fn write(&self, index: usize, values: &mut [f32]) {
        for (pair, &frequency) in values.chunks_exact_mut(2).zip(&self.frequencies) {
            let angle = match self.flavor {
                Flavor::Lfm2 => ((self.reach as f64 - index as f64) * frequency) as f32,
                Flavor::Parakeet => frequency as f32 * (self.reach as f32 - index as f32),
            };
            (pair[0], pair[1]) = (angle.sin(), angle.cos());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::conformers::tests::{Writer, same_on_card};
    use crate::tensor::TensorType;
    use crate::testing::Rng;

    const BLOCKS: usize = 2;
    const BANDS: usize = 16;
    /// Channels of the first convolutions, and the width of the rows that come out.
    const CHANNELS: usize = 8;
    const OUTPUT: usize = 48;

    /// A tiny Conformer with random weights.
    #[derive(Clone, Copy, Debug)]
    struct Tiny {
        kind: &'static str,
        ty: TensorType,
        width: usize,
        heads: usize,
        n_ff: usize,
        taps: usize,
    }

    impl Tiny {
        fn projector(&self) -> Projector {
            let (width, n_ff, ty) = (self.width, self.n_ff, self.ty);
            let mut file = Writer::new(
                self.kind,
                &[
                    ("embedding_length", width),
                    ("feed_forward_length", n_ff),
                    ("block_count", BLOCKS),
                    ("attention.head_count", self.heads),
                    ("num_mel_bins", BANDS),
                ],
            );
            for (number, sides) in [
                (0, [3, 3, 1, CHANNELS]),
                (2, [3, 3, 1, CHANNELS]),
                (3, [1, 1, CHANNELS, CHANNELS]),
                (5, [3, 3, 1, CHANNELS]),
                (6, [1, 1, CHANNELS, CHANNELS]),
            ] {
                let name = format!("a.conv1d.{number}");
                file.floats(&format!("{name}.weight"), &sides, (-0.6, 0.6));
                file.floats(&format!("{name}.bias"), &[CHANNELS], (-0.3, 0.3));
            }
            let read = BANDS / 8 * CHANNELS;
            file.map("a.pre_encode.out", (read, width), TensorType::F32);
            let parakeet = self.kind == "parakeet";
            let positions = if parakeet { width } else { POSITIONS };
            for block in 0..BLOCKS {
                let name = |part: &str| format!("a.blk.{block}.{part}");
                for suffix in ["", "_1"] {
                    file.norm(&name(&format!("ffn_norm{suffix}")), width);
                    file.map(&name(&format!("ffn_up{suffix}")), (width, n_ff), ty);
                    file.map(&name(&format!("ffn_down{suffix}")), (n_ff, width), ty);
                }
                for map in ["attn_q", "attn_k", "attn_v", "attn_out", "conv_pw2"] {
                    file.map(&name(map), (width, width), ty);
                }
                file.map(&name("conv_pw1"), (width, 2 * width), ty);
                file.map(&name("linear_pos"), (positions, width), ty);
                for norm in ["ln1", "norm_conv", "ln2", "conv_norm"] {
                    file.norm(&name(norm), width);
                }
                for bias in ["pos_bias_u", "pos_bias_v"] {
                    file.floats(&name(bias), &[width], (-0.5, 0.5));
                }
                file.floats(&name("conv_dw.weight"), &[self.taps, width], (-0.5, 0.5));
                file.floats(&name("conv_dw.bias"), &[width], (-0.3, 0.3));
                if parakeet {
                    file.floats(&name("conv_norm_mean"), &[width], (-0.3, 0.3));
                    file.floats(&name("conv_norm_var"), &[width], (0.2, 1.5));
                }
            }
            match parakeet {
                true => {
                    file.floats("a.mel_filters", &[FFT / 2 + 1, BANDS], (0.0, 0.1));
                    file.floats("a.window", &[WINDOW], (0.0, 1.0));
                    file.floats("mm.a.norm_pre.weight", &[width], (0.5, 1.5));
                    file.map("mm.a.mlp.1", (width, 256), ty);
                    file.map("mm.a.mlp.2", (256, OUTPUT), ty);
                }
                false => {
                    file.norm("mm.a.mlp.0", width);
                    file.map("mm.a.mlp.1", (width, 256), ty);
                    file.map("mm.a.mlp.3", (256, OUTPUT), ty);
                }
            }
            file.projector()
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_computes_what_the_cpu_does() {
        let lfm2 = Tiny {
            kind: "lfm2a",
            ty: TensorType::F16,
            width: 64,
            heads: 4,
            n_ff: 128,
            taps: 9,
        };
        let parakeet = Tiny {
            kind: "parakeet",
            ..lfm2
        };
        let tinies = [
            lfm2,
            Tiny {
                ty: TensorType::Q8_0,
                width: 256,
                ..lfm2
            },
            Tiny {
                ty: TensorType::Q4K,
                width: 256,
                heads: 2,
                n_ff: 512,
                taps: 31,
                ..lfm2
            },
            Tiny {
                width: 384,
                heads: 2,
                n_ff: 300,
                ..lfm2
            },
            parakeet,
            Tiny {
                ty: TensorType::Q8_0,
                width: 1024,
                heads: 8,
                n_ff: 2048,
                ..parakeet
            },
        ];
        for tiny in tinies {
            let encoder = Conformer::bind(&tiny.projector()).unwrap();
            // Parakeet attends to a window in the longest one.
            same_on_card(
                &format!("{tiny:?}"),
                &|| tiny.projector(),
                &encoder.card,
                &|projector, count| {
                    let frames = 8 * count;
                    let lines = Rng(count as u64).floats(frames * BANDS, -2.0, 2.0);
                    encoder.rows(projector, &lines, frames)
                },
            );
        }
    }
}
