//! Gemma 4's encoder of sounds (`gemma4a`), as llama.cpp's `mtmd` runs it.
//!
//! The sound is read 30 seconds at a time, each piece media of its own. Its
//! spectrogram has 128 bands on HTK's mel scale, of the magnitudes of
//! frames of 512 samples with a window of 320, 160 apart, and the natural
//! log of each, with 160 samples of silence before the sound.
//!
//! Two convolutions of 3 by 3 and stride 2 over time and bands, each with a
//! layer norm over its channels and ReLU, make a row of every four frames,
//! and a map makes it the encoder's width. Conformer blocks follow:
//!
//! ```text
//! x += 0.5 * norm(down(silu(up(norm(x)))))       half a network
//! x += norm(out(local attention(norm(x))))       12 frames back
//! x += pw2(silu(norm(depthwise(glu(pw1(norm(x)))))))
//! x += 0.5 * norm(down(silu(up(norm(x)))))       the other half
//! x = norm(x)
//! ```
//!
//! Each row attends to itself and the 11 rows before it. Its scores add the
//! keys' and those of learned maps of sines of the distance (Transformer-XL's
//! relative positions), and are capped at 50 with tanh. The depthwise
//! convolution reads the 4 rows before each, and nothing after. Every map
//! has its input and output clamped where the file says. A map, an RMS norm
//! and a last map make rows of the language model's width.
//!
//! Gemma 3n's encoder (`gemma3na`), Google's USM, is built the same way, as
//! transformers runs it: llama.cpp has no graph for it. Its spectrogram is
//! of frames of 512 samples with HTK's pre-emphasis, 160 apart, through an
//! FFT of 1,024, on HTK's mel scale from 125 Hz to 7,600 Hz, its log floored
//! at 10^-5, of the sound padded at its start to whole 128 samples. Its
//! convolutions pad no frame before and two after, and are normalized over
//! the bands and channels of all the frames so far (a cumulative group
//! norm). Each row attends to itself and the 12 rows before it, the keys
//! unscaled, and its file gives the queries' scales before softplus. Every
//! fourth row is kept after the blocks, and an RMS norm, a map and a norm
//! without gains make the language model's rows: 188 for every 30 seconds,
//! the rows past the sound's being those of its padding token.

use std::sync::Arc;

use super::vit::{self, Clamp};
use super::{Kind, Projector};
use crate::audio::fft::{Complex, RealFft};
use crate::audio::mel::{MagnitudeMel, Scale, mel_filters};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media};

/// Samples of a piece of the sound: 30 seconds.
const SEGMENT: usize = 30 * 16_000;

/// The frames of the spectrogram, and where they start.
const FFT: usize = 512;
const WINDOW: usize = 320;
const HOP: usize = 160;

/// How far back a row attends: itself and the 11 rows before it. llama.cpp
/// reads the queries in blocks of 12 against 24 keys, which gives the same.
const PAST: usize = 12;

/// The epsilon of every norm, which llama.cpp fixes for Gemma 4's sounds.
const EPS: f32 = 1e-6;

/// What the scores are capped at.
const SOFTCAP: f32 = 50.0;

/// Gemma 3n's spectrogram: frames of 512 samples, read with the one before
/// for the pre-emphasis, through an FFT of 1,024, floored at 10^-5, from 125
/// Hz to 7,600 Hz, of a sound padded to whole 128 samples.
const FRAME_3N: usize = 512;
const FFT_3N: usize = 1024;
const PREEMPHASIS: f32 = 0.97;
const FLOOR_3N: f32 = 1e-5;
const BANDS_HZ_3N: (f64, f64) = (125.0, 7600.0);
const ALIGN_3N: usize = 128;

/// Gemma 3n's rows a key reaches back, itself included, the epsilon of its
/// cumulative group norms, the rows kept after the blocks, and the rows of
/// every 30 seconds.
const KEYS_3N: usize = 13;
const GROUP_EPS_3N: f64 = 1e-3;
const REDUCTION_3N: usize = 4;
const ROWS_3N: usize = 188;

/// A map with the clamps of its input and output, where the file has them.
struct Map {
    linear: Linear,
    clamp: Option<Clamp>,
}

impl Map {
    fn bind(projector: &Projector, name: &str, rows: usize, cols: usize) -> Result<Map> {
        Ok(Map {
            linear: projector.linear(name, rows, cols)?,
            clamp: vit::clamp_of(projector, name),
        })
    }

    /// The map of `x`, rows of `cols`.
    fn apply(&self, projector: &Projector, x: &[f32], cols: usize) -> Vec<f32> {
        let n = x.len() / cols;
        let mut out = vec![0.0f32; n * self.linear.rows];
        match self.clamp {
            Some(clamp) => {
                let input = clamp.input(x);
                vit::multiply(projector, &input, cols, &mut [(&self.linear, &mut out)]);
                clamp.output(&mut out);
            }
            None => vit::multiply(projector, x, cols, &mut [(&self.linear, &mut out)]),
        }
        out
    }
}

/// Half a feed-forward network, before attention or after the convolution.
struct HalfNetwork {
    norm: Vec<f32>,
    up: Map,
    down: Map,
    post: Option<Vec<f32>>,
}

/// Attention to the rows near each.
struct Attention {
    norm: Option<Vec<f32>>,
    q: Map,
    k: Map,
    v: Map,
    out: Map,
    /// Each dimension's scale of the queries and of the keys.
    q_scale: Option<Vec<f32>>,
    k_scale: Option<Vec<f32>>,
    /// The map of the sines of the distances into keys.
    relative: Option<Linear>,
    post: Option<Vec<f32>>,
}

/// The convolution module.
struct Convolution {
    norm: Vec<f32>,
    pw1: Map,
    /// The depthwise kernel: `taps` weights a channel.
    depthwise: Vec<f32>,
    taps: usize,
    bias: Option<Vec<f32>>,
    after: Option<Vec<f32>>,
    pw2: Map,
}

/// One Conformer block.
struct Block {
    first: HalfNetwork,
    attention: Attention,
    convolution: Convolution,
    second: HalfNetwork,
    out_norm: Option<Vec<f32>>,
}

/// One of the two convolutions that make a row of four frames: kernels of
/// 3 by 3 for each channel in, a column after another, and the gains of
/// the norm over its channels.
struct Subsample {
    kernels: Linear,
    channels: usize,
    norm: Option<Vec<f32>>,
}

/// What Gemma 3n's encoder has beside Gemma 4's.
struct Gemma3n {
    fft: RealFft,
    /// The periodic Hann window of a frame.
    window: Vec<f32>,
    /// Each band's first bin and its weights.
    filters: Vec<(usize, Vec<f32>)>,
    /// The gains of each convolution's cumulative group norm.
    group_gains: [Vec<f32>; 2],
    /// The row of the padding token, as the language model reads it.
    padding: Vec<f32>,
}

impl Gemma3n {
    /// The log-mel frames of `samples`, frame after frame, `bands` each, as
    /// Gemma 3n's feature extractor makes them, and whether the first frame
    /// starts in the zeros put before the sound.
    fn spectrogram(&self, samples: &[f32], bands: usize) -> (Vec<f32>, usize, bool) {
        let pad = (ALIGN_3N - samples.len() % ALIGN_3N) % ALIGN_3N;
        let mut padded = vec![0.0f32; pad];
        padded.extend_from_slice(samples);
        // Frames of one sample more than read, as the extractor unfolds them.
        let frames = match padded.len() > FRAME_3N {
            true => (padded.len() - FRAME_3N - 1) / HOP + 1,
            false => 0,
        };
        let mut out = vec![0.0f32; frames * bands];
        let mut frame = vec![0.0f32; FFT_3N];
        let mut spectrum = vec![Complex::default(); FFT_3N / 2 + 1];
        let mut magnitude = vec![0.0f32; FFT_3N / 2 + 1];
        for (index, row) in out.chunks_mut(bands).enumerate() {
            let x = &padded[index * HOP..index * HOP + FRAME_3N];
            // HTK's pre-emphasis: the first sample scaled, each other less
            // the one before.
            frame[0] = x[0] * (1.0 - PREEMPHASIS) * self.window[0];
            for j in 1..FRAME_3N {
                frame[j] = (x[j] - PREEMPHASIS * x[j - 1]) * self.window[j];
            }
            self.fft.forward(&frame, &mut spectrum);
            for (value, bin) in magnitude.iter_mut().zip(&spectrum) {
                *value = bin.norm().sqrt();
            }
            for (out, (first, weights)) in row.iter_mut().zip(&self.filters) {
                let bins = &magnitude[*first..*first + weights.len()];
                let sum: f32 = bins.iter().zip(weights).map(|(m, w)| m * w).sum();
                *out = sum.max(FLOOR_3N).ln();
            }
        }
        (out, frames, pad > 0)
    }
}

/// Gemma 3n's mel filters, as its extractor's `create_fb_matrix` makes them
/// in double precision: triangles on HTK's scale from 125 Hz to 7,600 Hz
/// over the bins of an FFT of 1,024 at 16 kHz, without equal areas. Each
/// band is its first bin and its weights from there on.
fn filters_3n(bands: usize) -> Vec<(usize, Vec<f32>)> {
    let bins = FFT_3N / 2 + 1;
    let to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let (low, high) = (to_mel(BANDS_HZ_3N.0), to_mel(BANDS_HZ_3N.1));
    let step = (high - low) / (bands + 1) as f64;
    let points: Vec<f64> = (0..bands + 2)
        .map(|i| match i == bands + 1 {
            true => high,
            false => low + step * i as f64,
        })
        .map(|mel| 700.0 * (10f64.powf(mel / 2595.0) - 1.0))
        .collect();
    // The bins' frequencies, in single precision as the extractor has them.
    let hz = |bin: usize| f64::from(bin as f32 * (16_000.0f32 / FFT_3N as f32));
    (0..bands)
        .map(|band| {
            let (left, center, right) = (points[band], points[band + 1], points[band + 2]);
            let weight = |bin: usize| {
                let f = hz(bin);
                let down = (f - left) / (center - left);
                let up = (right - f) / (right - center);
                down.min(up).max(0.0) as f32
            };
            let first = (0..bins).find(|&bin| weight(bin) > 0.0).unwrap_or(0);
            let last = (0..bins)
                .rev()
                .find(|&bin| weight(bin) > 0.0)
                .unwrap_or(first);
            (first, (first..=last).map(weight).collect())
        })
        .collect()
}

/// Gemma 4's encoder of sounds, and Gemma 3n's.
pub(crate) struct Gemma4Audio {
    mel: MagnitudeMel,
    bands: usize,
    subsample: [Subsample; 2],
    input: Map,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    out: Option<Map>,
    soft_norm: Option<Vec<f32>>,
    projection: Option<Map>,
    /// The rows a key reaches back, itself included.
    keys: usize,
    three_n: Option<Box<Gemma3n>>,
}

/// The rows the encoder makes of a piece of `frames` frames: two halvings.
fn rows_of(frames: usize) -> usize {
    let half = |n: usize| if n == 0 { 0 } else { (n - 1) / 2 + 1 };
    half(half(frames))
}

/// The frames of a piece of `samples` samples, as PyTorch unfolds them
/// and llama.cpp counts them: a piece shorter than a frame still has one,
/// as division rounds toward zero.
fn frames_of(samples: usize) -> usize {
    let numerator = (samples + WINDOW / 2) as i64 - (WINDOW as i64 + 1);
    (numerator / HOP as i64 + 1).max(0) as usize
}

/// How many rows [`Gemma4Audio::encode`] makes of `samples` samples.
pub(crate) fn rows_for(samples: usize) -> usize {
    (0..samples)
        .step_by(SEGMENT)
        .map(|start| rows_of(frames_of(SEGMENT.min(samples - start))))
        .sum()
}

/// How many rows Gemma 3n's encoder makes of `samples` samples: 188 for
/// every 30 seconds.
pub(crate) fn rows_for_3n(samples: usize) -> usize {
    samples.div_ceil(SEGMENT).max(1) * ROWS_3N
}

impl Gemma4Audio {
    pub fn bind(projector: &Projector) -> Result<Gemma4Audio> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let three_n = settings.projector == "gemma3na";
        let bands = file.get_usize("clip.audio.num_mel_bins").unwrap_or(128);
        let (width, heads) = (settings.width, settings.heads);
        if heads == 0 || width % heads != 0 || width % 2 != 0 {
            return Err(Error::format("the heads do not divide the width"));
        }
        let optional = |name: &str, len: usize| -> Result<Option<Vec<f32>>> {
            match file.tensor(name) {
                Some(_) => Ok(Some(projector.vector(name, len)?)),
                None => Ok(None),
            }
        };
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let mut inputs = 1;
        let mut subsample = Vec::new();
        let mut freq = bands;
        for index in 0..2 {
            let name = format!("a.conv1d.{index}.weight");
            let tensor = file
                .tensor(&name)
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
            let channels = tensor.dims.get(3).copied().unwrap_or(0);
            let kernels = vit::matrix_of(projector, &name, channels)?;
            if kernels.matrix.cols != inputs * 9 {
                return Err(Error::format(format!("{name} is not a 3 by 3 convolution")));
            }
            let mut kernels = kernels;
            kernels.bias = optional(&format!("a.conv1d.{index}.bias"), channels)?;
            subsample.push(Subsample {
                kernels,
                channels,
                norm: optional(&format!("a.conv1d.{index}.norm.weight"), channels)?,
            });
            inputs = channels;
            freq = (freq - 1) / 2 + 1;
        }
        // Gemma 3n's converter writes its input map as `a.pre_encode.out`,
        // which its comment calls a mistake.
        let input_name = match three_n && file.tensor("a.input_projection.weight").is_none() {
            true => "a.pre_encode.out",
            false => "a.input_projection",
        };
        let input = Map::bind(projector, input_name, width, freq * inputs)?;
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            let vector = |part: &str| projector.vector(&name(part), width);
            let half = |suffix: &str| -> Result<HalfNetwork> {
                let up = name(&format!("ffn_up{suffix}"));
                let n_ff = rows(&format!("{up}.weight"))?;
                Ok(HalfNetwork {
                    norm: vector(&format!("ffn_norm{suffix}.weight"))?,
                    up: Map::bind(projector, &up, n_ff, width)?,
                    down: Map::bind(projector, &name(&format!("ffn_down{suffix}")), width, n_ff)?,
                    post: optional(&name(&format!("ffn_post_norm{suffix}.weight")), width)?,
                })
            };
            let head_dim = width / heads;
            // Gemma 3n's file gives the queries' scales before softplus, and
            // names the norm after attention `ln2` and the block's last one
            // `layer_pre_norm`.
            // Gemma 3n's converter writes the scales without `.weight`.
            let mut q_scale = match optional(&name("per_dim_scale.weight"), head_dim)? {
                Some(scale) => Some(scale),
                None => optional(&name("per_dim_scale"), head_dim)?,
            };
            if three_n {
                for scale in q_scale.iter_mut().flatten() {
                    *scale = (1.0 + scale.exp()).ln();
                }
            }
            let relative = ["attn_k_rel", "linear_pos"]
                .into_iter()
                .find(|part| file.tensor(&name(&format!("{part}.weight"))).is_some());
            let attention = Attention {
                norm: match optional(&name("attn_pre_norm.weight"), width)? {
                    Some(norm) => Some(norm),
                    None => optional(&name("ln1.weight"), width)?,
                },
                q: Map::bind(projector, &name("attn_q"), width, width)?,
                k: Map::bind(projector, &name("attn_k"), width, width)?,
                v: Map::bind(projector, &name("attn_v"), width, width)?,
                out: Map::bind(projector, &name("attn_out"), width, width)?,
                q_scale,
                k_scale: optional(&name("per_dim_k_scale.weight"), head_dim)?,
                relative: match relative {
                    Some(part) => Some(projector.linear(&name(part), width, width)?),
                    None => None,
                },
                post: match three_n {
                    true => optional(&name("ln2.weight"), width)?,
                    false => optional(&name("attn_post_norm.weight"), width)?,
                },
            };
            // llama.cpp reads `conv_norm` before the convolution and
            // `norm_conv` after it, the names being swapped in the files.
            let depthwise_name = name("conv_dw.weight");
            let taps = file
                .tensor(&depthwise_name)
                .and_then(|tensor| tensor.dims.first().copied())
                .ok_or_else(|| Error::format(format!("missing tensor: {depthwise_name}")))?;
            let kernel = vit::matrix_of(projector, &depthwise_name, width)?;
            let mut depthwise = vec![0.0f32; width * taps];
            for (channel, row) in depthwise.chunks_mut(taps).enumerate() {
                super::vision::read_row(file.mapping(), &kernel.matrix, channel, row);
            }
            let convolution = Convolution {
                norm: vector("conv_norm.weight")?,
                pw1: Map::bind(projector, &name("conv_pw1"), 2 * width, width)?,
                depthwise,
                taps,
                bias: optional(&name("conv_dw.bias"), width)?,
                after: optional(&name("norm_conv.weight"), width)?,
                pw2: Map::bind(projector, &name("conv_pw2"), width, width)?,
            };
            blocks.push(Block {
                first: half("")?,
                attention,
                convolution,
                second: half("_1")?,
                out_norm: match three_n {
                    true => optional(&name("layer_pre_norm.weight"), width)?,
                    false => optional(&name("ln2.weight"), width)?,
                },
            });
        }
        let out = match file.tensor("a.pre_encode.out.weight").filter(|_| !three_n) {
            Some(_) => Some(Map::bind(
                projector,
                "a.pre_encode.out",
                rows("a.pre_encode.out.weight")?,
                width,
            )?),
            None => None,
        };
        let after = out.as_ref().map_or(width, |map| map.linear.rows);
        let projection = match file.tensor("mm.a.input_projection.weight") {
            Some(_) => {
                let output = rows("mm.a.input_projection.weight")?;
                Some(Map::bind(
                    projector,
                    "mm.a.input_projection",
                    output,
                    after,
                )?)
            }
            None => None,
        };
        let filters = mel_filters(bands, FFT, 16_000, Scale::Htk, false);
        let mut subsample: [Subsample; 2] = subsample
            .try_into()
            .map_err(|_| Error::format("the sound has not two convolutions"))?;
        let soft_norm = optional("mm.a.soft_emb_norm.weight", after)?;
        let three_n = match three_n {
            true => {
                // Its convolutions' norms are cumulative group norms.
                let gains = |conv: &mut Subsample| {
                    conv.norm
                        .take()
                        .ok_or_else(|| Error::format("missing tensor: a.conv1d.N.norm.weight"))
                };
                let group_gains = [gains(&mut subsample[0])?, gains(&mut subsample[1])?];
                // The padding token's row: the last of the table of sounds'
                // tokens, normalized, mapped and normalized again.
                let table = "mm.a.embedding.weight";
                let tokens = file
                    .tensor(table)
                    .map(|tensor| tensor.n_elements() / after.max(1))
                    .filter(|&tokens| tokens > 0)
                    .ok_or_else(|| Error::format(format!("missing tensor: {table}")))?;
                let matrix = vit::matrix_of(projector, table, tokens)?.matrix;
                let mut padding = vec![0.0f32; after];
                super::vision::read_row(file.mapping(), &matrix, tokens - 1, &mut padding);
                vit::rms_norm(
                    &mut padding,
                    &projector.vector("mm.a.hard_emb_norm.weight", after)?,
                    EPS,
                );
                let map = projection
                    .as_ref()
                    .ok_or_else(|| Error::format("missing tensor: mm.a.input_projection.weight"))?;
                let mut padding = map.apply(projector, &padding, after);
                let ones = vec![1.0f32; padding.len()];
                vit::rms_norm(&mut padding, &ones, EPS);
                let window = (0..FRAME_3N)
                    .map(|i| {
                        let angle = 2.0 * std::f32::consts::PI * i as f32 / FRAME_3N as f32;
                        0.5 * (1.0 - angle.cos())
                    })
                    .collect();
                Some(Box::new(Gemma3n {
                    fft: RealFft::new(FFT_3N),
                    window,
                    filters: filters_3n(bands),
                    group_gains,
                    padding,
                }))
            }
            false => None,
        };
        Ok(Gemma4Audio {
            mel: MagnitudeMel::new(FFT, WINDOW, HOP, filters, 0.001),
            bands,
            subsample,
            input,
            blocks,
            width,
            heads,
            soft_norm,
            out,
            projection,
            keys: match three_n {
                Some(_) => KEYS_3N,
                None => PAST,
            },
            three_n,
        })
    }

    /// The width of the rows it makes.
    pub fn output(&self) -> usize {
        match (&self.projection, &self.out) {
            (Some(map), _) | (None, Some(map)) => map.linear.rows,
            (None, None) => self.width,
        }
    }

    /// The media of a sound at 16 kHz: one for every 30 seconds.
    pub fn encode(
        &self,
        projector: &Projector,
        samples: &[f32],
        id: u64,
    ) -> Result<Vec<Arc<Media>>> {
        let mut out = Vec::new();
        for (index, piece) in samples.chunks(SEGMENT).enumerate() {
            let id = id ^ (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if let Some(three_n) = &self.three_n {
                // Always 188 rows, those past the sound's of the padding.
                let (mel, frames, masked) = three_n.spectrogram(piece, self.bands);
                let mut rows = match frames {
                    0 => Vec::new(),
                    _ => self.rows(projector, mel, frames, masked),
                };
                let width = self.output();
                rows.truncate(ROWS_3N * width);
                while rows.len() < ROWS_3N * width {
                    rows.extend_from_slice(&three_n.padding);
                }
                out.push(Arc::new(Media::new(rows, width, Layout::Line, id)?));
                continue;
            }
            let frames = frames_of(piece.len());
            if frames == 0 {
                continue;
            }
            // 160 samples of silence before the sound, and zeros after it.
            let mut padded = vec![0.0f32; WINDOW / 2];
            padded.extend_from_slice(piece);
            let mel = self.mel.frames(&padded, frames);
            // Frames as lines of bands.
            let mut x = vec![0.0f32; frames * self.bands];
            for band in 0..self.bands {
                for frame in 0..frames {
                    x[frame * self.bands + band] = mel[band * frames + frame];
                }
            }
            let rows = self.rows(projector, x, frames, false);
            out.push(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?));
        }
        if out.is_empty() {
            return Err(Error::invalid("the sound is too short to hear"));
        }
        Ok(out)
    }

    /// The rows of a spectrogram of `frames` frames, a line of bands each.
    /// Where `masked` is set, the first frame started in the padding before
    /// the sound: Gemma 3n's first row is then no key, reads nothing into
    /// its convolutions and becomes the padding's row.
    fn rows(&self, projector: &Projector, x: Vec<f32>, frames: usize, masked: bool) -> Vec<f32> {
        // Gemma 4's convolutions have a frame of silence before the sound,
        // Gemma 3n's none and two after.
        let before = usize::from(self.three_n.is_none());
        let (mut x, mut time, mut freq, mut channels) = (x, frames, self.bands, 1);
        for (index, conv) in self.subsample.iter().enumerate() {
            let (out_time, out_freq) = ((time - 1) / 2 + 1, (freq - 1) / 2 + 1);
            let cols = channels * 9;
            let mut patches = vec![0.0f32; out_time * out_freq * cols];
            for ot in 0..out_time {
                for of in 0..out_freq {
                    let row = &mut patches[(ot * out_freq + of) * cols..][..cols];
                    for kt in 0..3 {
                        let t = (2 * ot + kt).wrapping_sub(before);
                        if t >= time {
                            continue;
                        }
                        for kf in 0..3 {
                            let f = (2 * of + kf).wrapping_sub(1);
                            if f >= freq {
                                continue;
                            }
                            let at = (t * freq + f) * channels;
                            for c in 0..channels {
                                row[c * 9 + kt * 3 + kf] = x[at + c];
                            }
                        }
                    }
                }
            }
            let mut y = vec![0.0f32; out_time * out_freq * conv.channels];
            vit::multiply(projector, &patches, cols, &mut [(&conv.kernels, &mut y)]);
            if let Some(three_n) = &self.three_n {
                cumulative_norm(
                    &mut y,
                    out_freq * conv.channels,
                    &three_n.group_gains[index],
                );
            }
            for row in y.chunks_mut(conv.channels) {
                if let Some(gains) = &conv.norm {
                    let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / row.len() as f64;
                    let var = row
                        .iter()
                        .map(|&v| (f64::from(v) - mean).powi(2))
                        .sum::<f64>()
                        / row.len() as f64;
                    let scale = 1.0 / (var + f64::from(EPS)).sqrt();
                    for (value, gain) in row.iter_mut().zip(gains) {
                        *value = ((f64::from(*value) - mean) * scale) as f32 * gain;
                    }
                }
                row.iter_mut().for_each(|value| *value = value.max(0.0));
            }
            (x, time, freq, channels) = (y, out_time, out_freq, conv.channels);
        }
        let d = self.width;
        let mut h = self.input.apply(projector, &x, freq * channels);
        let n = time;
        let relative_rows = sines(d);
        for block in &self.blocks {
            self.half(projector, &block.first, &mut h);
            self.attend(
                projector,
                &block.attention,
                &relative_rows,
                &mut h,
                n,
                masked,
            );
            if masked {
                h[..d].fill(0.0);
            }
            self.convolve(projector, &block.convolution, &mut h, n);
            self.half(projector, &block.second, &mut h);
            if let Some(norm) = &block.out_norm {
                for row in h.chunks_mut(d) {
                    vit::rms_norm(row, norm, EPS);
                }
            }
        }
        // Gemma 3n keeps every fourth row.
        if self.three_n.is_some() {
            h = h
                .chunks(d)
                .step_by(REDUCTION_3N)
                .flatten()
                .copied()
                .collect();
        }
        let (mut h, mut cols) = (h, d);
        if let Some(out) = &self.out {
            h = out.apply(projector, &h, cols);
            cols = out.linear.rows;
        }
        for row in h.chunks_mut(cols) {
            let ones;
            let gains = match &self.soft_norm {
                Some(gains) => gains,
                None => {
                    ones = vec![1.0f32; cols];
                    &ones
                }
            };
            vit::rms_norm(row, gains, EPS);
        }
        let mut rows = match &self.projection {
            Some(map) => map.apply(projector, &h, cols),
            None => h,
        };
        // Gemma 3n's rows are normalized again, without gains, and a first
        // row of the padding is the padding's row.
        if let Some(three_n) = &self.three_n {
            let width = self.output();
            let ones = vec![1.0f32; width];
            for row in rows.chunks_mut(width) {
                vit::rms_norm(row, &ones, EPS);
            }
            if masked {
                rows[..width].copy_from_slice(&three_n.padding);
            }
        }
        rows
    }

    /// Half a network, added at half its weight.
    fn half(&self, projector: &Projector, net: &HalfNetwork, x: &mut [f32]) {
        let d = self.width;
        let mut normed = x.to_vec();
        for row in normed.chunks_mut(d) {
            vit::rms_norm(row, &net.norm, EPS);
        }
        let mut up = net.up.apply(projector, &normed, d);
        let n_ff = net.up.linear.rows;
        up.iter_mut()
            .for_each(|value| *value = *value / (1.0 + (-*value).exp()));
        let mut down = net.down.apply(projector, &up, n_ff);
        if let Some(post) = &net.post {
            for row in down.chunks_mut(d) {
                vit::rms_norm(row, post, EPS);
            }
        }
        x.iter_mut().zip(&down).for_each(|(x, y)| *x += 0.5 * y);
    }

    /// Attention of each of `n` rows to itself and the rows just before it.
    /// A `masked` first row is no key, and attends to nothing.
    fn attend(
        &self,
        projector: &Projector,
        att: &Attention,
        sines: &[f32],
        x: &mut [f32],
        n: usize,
        masked: bool,
    ) {
        let d = self.width;
        let heads = self.heads;
        let head_dim = d / heads;
        let mut normed = x.to_vec();
        if let Some(norm) = &att.norm {
            for row in normed.chunks_mut(d) {
                vit::rms_norm(row, norm, EPS);
            }
        }
        let mut q = att.q.apply(projector, &normed, d);
        let mut k = att.k.apply(projector, &normed, d);
        let v = att.v.apply(projector, &normed, d);
        let q_scale = (1.0f32 / (head_dim as f32).sqrt()) / 2.0f32.ln();
        // Gemma 4 scales its keys too, Gemma 3n not.
        let k_scale = match self.three_n {
            Some(_) => 1.0,
            None => (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln(),
        };
        for (values, scale, dims) in [
            (&mut q, q_scale, &att.q_scale),
            (&mut k, k_scale, &att.k_scale),
        ] {
            for head in values.chunks_mut(head_dim) {
                head.iter_mut().for_each(|value| *value *= scale);
                if let Some(dims) = dims {
                    head.iter_mut()
                        .zip(dims)
                        .for_each(|(value, by)| *value *= by);
                }
            }
        }
        // The keys of the distances: row `r` for a distance of `PAST - r`.
        let relative = att.relative.as_ref().map(|map| {
            let mut out = vec![0.0f32; (PAST + 1) * d];
            vit::multiply(projector, sines, d, &mut [(map, &mut out)]);
            out
        });
        let mut attended = vec![0.0f32; n * d];
        let mut scores = [0.0f32; KEYS_3N];
        for query in usize::from(masked)..n {
            let first = (query + 1)
                .saturating_sub(self.keys)
                .max(usize::from(masked));
            for head in 0..heads {
                let at = head * head_dim;
                let qh = &q[query * d + at..][..head_dim];
                let count = query + 1 - first;
                let mut top = f32::NEG_INFINITY;
                for (slot, key) in (first..=query).enumerate() {
                    let kh = &k[key * d + at..][..head_dim];
                    let mut score: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    if let Some(relative) = &relative {
                        let r = PAST - (query - key);
                        let rh = &relative[r * d + at..][..head_dim];
                        score += qh.iter().zip(rh).map(|(a, b)| a * b).sum::<f32>();
                    }
                    let capped = (score / SOFTCAP).tanh() * SOFTCAP;
                    scores[slot] = capped;
                    top = top.max(capped);
                }
                let mut sum = 0.0f32;
                for score in &mut scores[..count] {
                    *score = (*score - top).exp();
                    sum += *score;
                }
                let out = &mut attended[query * d + at..][..head_dim];
                for (slot, key) in (first..=query).enumerate() {
                    let weight = scores[slot] / sum;
                    let vh = &v[key * d + at..][..head_dim];
                    out.iter_mut()
                        .zip(vh)
                        .for_each(|(out, v)| *out += weight * v);
                }
            }
        }
        let mut out = att.out.apply(projector, &attended, d);
        if let Some(post) = &att.post {
            for row in out.chunks_mut(d) {
                vit::rms_norm(row, post, EPS);
            }
        }
        vit::add(x, &out);
    }

    /// The convolution module over `n` rows.
    fn convolve(&self, projector: &Projector, conv: &Convolution, x: &mut [f32], n: usize) {
        let d = self.width;
        let mut normed = x.to_vec();
        for row in normed.chunks_mut(d) {
            vit::rms_norm(row, &conv.norm, EPS);
        }
        let doubled = conv.pw1.apply(projector, &normed, d);
        // GLU: the first half times the sigmoid of the second.
        let mut glu = vec![0.0f32; n * d];
        for (out, row) in glu.chunks_mut(d).zip(doubled.chunks(2 * d)) {
            let (value, gate) = row.split_at(d);
            for ((out, value), gate) in out.iter_mut().zip(value).zip(gate) {
                *out = value * (1.0 / (1.0 + (-gate).exp()));
            }
        }
        // Each channel over the `taps - 1` rows before each and the row.
        let taps = conv.taps;
        let mut y = vec![0.0f32; n * d];
        for t in 0..n {
            for c in 0..d {
                let kernel = &conv.depthwise[c * taps..(c + 1) * taps];
                let mut sum = 0.0f32;
                for (tap, weight) in kernel.iter().enumerate() {
                    let back = taps - 1 - tap;
                    if t >= back {
                        sum += weight * glu[(t - back) * d + c];
                    }
                }
                y[t * d + c] = sum;
            }
        }
        for row in y.chunks_mut(d) {
            if let Some(bias) = &conv.bias {
                vit::add(row, bias);
            }
            if let Some(after) = &conv.after {
                vit::rms_norm(row, after, EPS);
            }
            row.iter_mut()
                .for_each(|value| *value = *value / (1.0 + (-*value).exp()));
        }
        let out = conv.pw2.apply(projector, &y, d);
        vit::add(x, &out);
    }
}

/// Gemma 3n's cumulative group norm of `y`, frames of `per_frame` values
/// (each band's channels together), with a gain for each channel: each
/// frame less the mean of the frames so far, over their deviation so far,
/// where each frame's deviations are from the mean as it stood at that
/// frame, as transformers computes it.
fn cumulative_norm(y: &mut [f32], per_frame: usize, gains: &[f32]) {
    let channels = gains.len().max(1);
    let (mut sum, mut squares) = (0.0f64, 0.0f64);
    for (t, frame) in y.chunks_mut(per_frame).enumerate() {
        sum += frame.iter().map(|&v| f64::from(v)).sum::<f64>();
        let count = ((t + 1) * per_frame) as f64;
        let mean = sum / count;
        squares += frame
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>();
        let scale = 1.0 / (squares / count + GROUP_EPS_3N).sqrt();
        for (i, value) in frame.iter_mut().enumerate() {
            *value = ((f64::from(*value) - mean) * scale) as f32 * gains[i % channels];
        }
    }
}

/// The sines and cosines of the distances `PAST` down to nothing, a row of
/// `d` each, as llama.cpp computes them in single precision.
fn sines(d: usize) -> Vec<f32> {
    let half = d / 2;
    let step = 10_000f32.ln() / (half.max(2) - 1) as f32;
    let mut out = vec![0.0f32; (PAST + 1) * d];
    for (row, values) in out.chunks_mut(d).enumerate() {
        let position = (PAST - row) as f32;
        for i in 0..half {
            let scaled = position * (-(i as f32) * step).exp();
            values[i] = scaled.sin();
            values[i + half] = scaled.cos();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_3n_filters_are_its_extractors() {
        // Each band's first and last bin and its first weights, from
        // transformers' `create_fb_matrix` with Gemma 3n's settings.
        let filters = filters_3n(128);
        let expected: [(usize, usize, usize, &[f32]); 4] = [
            (0, 9, 9, &[0.952_024_5]),
            (1, 9, 10, &[0.047_975_53, 0.923_173_4]),
            (64, 122, 127, &[0.273_066_5, 0.606_711_1, 0.940_355_7]),
            (127, 468, 486, &[0.029_911_57, 0.137_962_98, 0.246_014_38]),
        ];
        for (band, first, last, weights) in expected {
            let (got_first, got) = &filters[band];
            assert_eq!(
                (*got_first, got_first + got.len() - 1),
                (first, last),
                "band {band}"
            );
            for (a, b) in got.iter().zip(weights) {
                assert!((a - b).abs() < 1e-6, "band {band}: {a} against {b}");
            }
        }
    }

    #[test]
    fn a_cumulative_norm_takes_the_frames_so_far() {
        // Two frames of two values, one channel: the first frame against its
        // own mean, the second against the mean of all four.
        let mut y = [1.0f32, 3.0, 5.0, 7.0];
        cumulative_norm(&mut y, 2, &[1.0]);
        let first = 1.0 / (1.0f64 + GROUP_EPS_3N).sqrt();
        assert!((f64::from(y[0]) + first).abs() < 1e-6 && (f64::from(y[1]) - first).abs() < 1e-6);
        // Means 2 and 4; deviations 1 + 1 at the first, then 1 + 9.
        let second = 1.0 / (12.0f64 / 4.0 + GROUP_EPS_3N).sqrt();
        assert!((f64::from(y[2]) - second).abs() < 1e-6);
        assert!((f64::from(y[3]) - 3.0 * second).abs() < 1e-6);
    }
}
