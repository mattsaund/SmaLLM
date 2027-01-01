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

use std::borrow::Cow;
use std::sync::Arc;

use super::conformers::{Described, Heard, OnCard};
use super::convolve::{BAND_FLOATS, Conv, Depthwise, Step, Walk, for_lines, room};
use super::hearing::name_of_piece;
use super::vit::{self, Activation, Clamp};
use super::{Kind, Projector};
use crate::audio::fft::{Complex, RealFft};
use crate::audio::mel::{MagnitudeMel, Scale, mel_filters};
use crate::error::{Error, Result};
use crate::kernels::tanh_approx;
use crate::model::{
    self, BlockWeights, BlocksShape, ConformerWeights, ConvolutionWeights, DistanceRows, Distances,
    FrontWeights, Given, HalfWeights, Halving, Layout, Limits, Linear, Media, Norm, Scaled, Turns,
};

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
                let input = clamp.input(projector, x);
                vit::multiply(projector, &input, cols, &mut [(&self.linear, &mut out)]);
                clamp.output(projector, &mut out);
            }
            None => vit::multiply(projector, x, cols, &mut [(&self.linear, &mut out)]),
        }
        out
    }
}

/// Half a feed-forward network, before attention or after the convolution.
struct HalfNetwork {
    norm: Norm,
    up: Map,
    down: Map,
    post: Option<Vec<f32>>,
}

impl HalfNetwork {
    /// What it makes goes through this before it joins the rows.
    fn after(&self) -> Scaled<'_> {
        match &self.post {
            Some(gains) => Scaled::NormTimes(gains, 0.5),
            None => Scaled::Times(0.5),
        }
    }

    /// The limits of its maps.
    fn limits(&self) -> Limits {
        let (up, down) = (self.up.clamp, self.down.clamp);
        Limits::of_network(Clamp::limits(up), Clamp::limits(down))
    }
}

/// Attention to the rows near each.
struct Attention {
    norm: Option<Norm>,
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

impl Attention {
    /// The keys of the distances, if it has any: row `r` for a distance of `PAST - r`.
    fn far(&self, projector: &Projector, sines: &[f32]) -> Option<Vec<f32>> {
        self.relative.as_ref().map(|map| {
            let mut out = vec![0.0f32; (PAST + 1) * map.rows];
            vit::multiply(projector, sines, map.matrix.cols, &mut [(map, &mut out)]);
            out
        })
    }
}

/// The convolution module.
struct Convolution {
    norm: Norm,
    pw1: Map,
    depthwise: Depthwise,
    after: Option<Vec<f32>>,
    pw2: Map,
}

/// One Conformer block.
struct Block {
    first: HalfNetwork,
    attention: Attention,
    convolution: Convolution,
    second: HalfNetwork,
    out_norm: Option<Norm>,
}

/// One of the two convolutions of 3 by 3 that make a row of four frames, and
/// the gains of the norm over its channels.
struct Subsample {
    conv: Conv,
    norm: Option<Norm>,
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
    /// The blocks on a graphics card.
    card: OnCard,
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
            let name = format!("a.conv1d.{index}");
            let conv = Conv::bind(projector, &name, 3)?;
            if conv.inputs != inputs {
                return Err(Error::format(format!("{name} is not a 3 by 3 convolution")));
            }
            let channels = conv.kernels.rows;
            let norm = optional(&format!("{name}.norm.weight"), channels)?;
            subsample.push(Subsample {
                conv,
                norm: norm.map(|gain| Norm {
                    gain,
                    bias: Vec::new(),
                }),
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
            // RMS norms have gains alone.
            let norm = |part: &str| -> Result<Norm> {
                Ok(Norm {
                    gain: projector.vector(&name(part), width)?,
                    bias: Vec::new(),
                })
            };
            let optional_norm = |part: &str| -> Result<Option<Norm>> {
                let there = file.tensor(&name(part)).is_some();
                there.then(|| norm(part)).transpose()
            };
            let half = |suffix: &str| -> Result<HalfNetwork> {
                let up = name(&format!("ffn_up{suffix}"));
                let n_ff = rows(&format!("{up}.weight"))?;
                Ok(HalfNetwork {
                    norm: norm(&format!("ffn_norm{suffix}.weight"))?,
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
                norm: match optional_norm("attn_pre_norm.weight")? {
                    Some(norm) => Some(norm),
                    None => optional_norm("ln1.weight")?,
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
            let taps = file
                .tensor(&name("conv_dw.weight"))
                .map(|tensor| tensor.cols())
                .ok_or_else(|| Error::format(format!("block {index} has no convolution")))?;
            let convolution = Convolution {
                norm: norm("conv_norm.weight")?,
                pw1: Map::bind(projector, &name("conv_pw1"), 2 * width, width)?,
                depthwise: Depthwise::bind(projector, &name("conv_dw"), width, (taps, 1))?,
                after: optional(&name("norm_conv.weight"), width)?,
                pw2: Map::bind(projector, &name("conv_pw2"), width, width)?,
            };
            blocks.push(Block {
                first: half("")?,
                attention,
                convolution,
                second: half("_1")?,
                out_norm: match three_n {
                    true => optional_norm("layer_pre_norm.weight")?,
                    false => optional_norm("ln2.weight")?,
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
                        .map(|norm| norm.gain)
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
            card: OnCard::default(),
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
            let id = name_of_piece(id, index);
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
            let mel = self.mel.frames(&padded, frames, projector.pool());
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
        let d = self.width;
        let mut h = self.run_through(projector, &x, frames).unwrap_or_else(|| {
            let (x, time) = self.subsampled(projector, x, frames);
            let mut h = self.input.apply(projector, &x, x.len() / time);
            self.run(projector, &mut h, masked);
            h
        });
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
        let gains = self.soft_norm.as_deref();
        vit::rms_norm_rows(projector, &mut h, cols, gains, EPS);
        let mut rows = match &self.projection {
            Some(map) => map.apply(projector, &h, cols),
            None => h,
        };
        // Gemma 3n's rows are normalized again, without gains, and a first
        // row of the padding is the padding's row.
        if let Some(three_n) = &self.three_n {
            let width = self.output();
            vit::rms_norm_rows(projector, &mut rows, width, None, EPS);
            if masked {
                rows[..width].copy_from_slice(&three_n.padding);
            }
        }
        rows
    }

    /// The rows that come out of the last block, if a graphics card does the convolutions
    /// and the blocks. The CPU does those convolutions for Gemma 3n, whose norms after them
    /// go over all lines so far.
    fn run_through(&self, projector: &Projector, lines: &[f32], frames: usize) -> Option<Vec<f32>> {
        if self.three_n.is_some() {
            return None;
        }
        let heard = Heard {
            given: Given::Lines(lines),
            rows: rows_of(frames),
            angles: &[],
            sees: &|row| (row + 1).saturating_sub(self.keys)..row + 1,
        };
        let described = || self.described(projector);
        self.card.run_through(projector, &heard, &described)
    }

    /// What the two convolutions make of a spectrogram of `frames` frames, a line of bands
    /// each: a line for every four frames, and how many those are.
    fn subsampled(&self, projector: &Projector, x: Vec<f32>, frames: usize) -> (Vec<f32>, usize) {
        // Gemma 4's have a frame of silence before the sound, Gemma 3n's none and two after.
        let before = usize::from(self.three_n.is_none());
        let (mut freq, mut time) = (self.bands, frames);
        let steps = [(); 2].map(|()| {
            let walk = Walk {
                stride: 2,
                before: (1, before),
                out: ((freq - 1) / 2 + 1, (time - 1) / 2 + 1),
            };
            let lines = time;
            (freq, time) = walk.out;
            Step {
                walk,
                taps: 3,
                lines,
            }
        });
        let places = |step: usize| steps[step].walk.out.0 * self.subsample[step].conv.kernels.rows;
        // Each line that comes out needs two of what the first one makes. The norms of Gemma 3n
        // go over all lines so far.
        let lines = match self.three_n {
            Some(_) => time,
            None => (BAND_FLOATS / (2 * places(0))).max(1),
        };
        let mut out = vec![0.0f32; time * places(1)];
        let (mut made, mut raw) = (Vec::new(), Vec::new());
        for (band, out) in out.chunks_mut(lines * places(1)).enumerate() {
            let first = band * lines;
            let made_here = first..first + out.len() / places(1);
            let parts = for_lines(&steps, made_here);
            let ((read, walk), second) = (&parts[0], parts[1].1);
            let x = &x[read.start * self.bands..read.end * self.bands];
            let sides = (self.bands, read.len());
            let y = room(&mut made, walk.out.1 * places(0));
            self.convolved(projector, 0, (x, sides), *walk, &mut raw, y);
            self.convolved(projector, 1, (y, walk.out), second, &mut raw, out);
        }
        (out, time)
    }

    /// What convolution `index` of those makes of `x`, a picture with these sides, after its
    /// norm and the activation. `raw` is for what it makes before the norm.
    fn convolved(
        &self,
        projector: &Projector,
        index: usize,
        (x, sides): (&[f32], (usize, usize)),
        walk: Walk,
        raw: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let Subsample { conv, norm } = &self.subsample[index];
        let raw = room(raw, out.len());
        conv.apply_to(projector, x, 1, sides, walk, raw);
        if let Some(three_n) = &self.three_n {
            let line = walk.out.0 * conv.kernels.rows;
            cumulative_norm(raw, line, &three_n.group_gains[index]);
        }
        match norm {
            Some(norm) => vit::layer_norm_rows(projector, raw, norm, EPS, out),
            None => out.copy_from_slice(raw),
        }
        vit::activate(projector, Activation::Relu, out);
    }

    /// Runs the blocks over rows, those of Gemma 3n on a graphics card where one does.
    fn run(&self, projector: &Projector, h: &mut [f32], masked: bool) {
        let d = self.width;
        let n = h.len() / d;
        // No row attends to a masked one. The convolutions read zeros there, as they do before
        // the first row, unless the map before them adds to those. So a card gets the rows
        // after it. It becomes the padding's row in the end.
        let mut maps = self.blocks.iter().map(|block| &block.convolution.pw1);
        let skipped = usize::from(masked) * d;
        let plain = !masked || maps.all(|map| map.linear.bias.is_none());
        let alone = plain && self.three_n.is_some();
        let sees = |row: usize| (row + 1).saturating_sub(self.keys)..row + 1;
        let described = || self.described(projector);
        let (all, rows) = (0..self.blocks.len(), &mut h[skipped..]);
        let rows = (rows, n - usize::from(masked));
        if alone && self.card.run(projector, rows, all, &sees, &described) {
            return;
        }
        let sines = sines(d);
        for block in &self.blocks {
            self.half(projector, &block.first, h);
            self.attend(projector, &block.attention, &sines, h, n, masked);
            if masked {
                h[..d].fill(0.0);
            }
            self.convolve(projector, &block.convolution, h, n);
            self.half(projector, &block.second, h);
            if let Some(norm) = &block.out_norm {
                vit::rms_norm_rows(projector, h, d, Some(&norm.gain), EPS);
            }
        }
    }

    /// The blocks as a graphics card takes them, and Gemma 4's convolutions before them.
    /// `None` where a block lacks a part that those of all known files have, where maps that
    /// read the same rows clamp them differently, or where the map before the blocks clamps
    /// any.
    fn described(&self, projector: &Projector) -> Option<Described<'_>> {
        let (width, head_dim) = (self.width, self.width / self.heads);
        let (q_scale, k_scale) = self.scales();
        let front = match self.three_n {
            Some(_) => None,
            None if self.input.clamp.is_some() => return None,
            None => {
                let halvings = self.subsample.iter().map(|step| Halving {
                    own: None,
                    map: &step.conv.kernels,
                    norm: step.norm.as_ref().map(|norm| (norm, EPS)),
                });
                Some(FrontWeights {
                    bands: self.bands,
                    halvings: halvings.collect(),
                    activation: model::Activation::Relu,
                    by_channel: false,
                    map: &self.input.linear,
                })
            }
        };
        let (sines, ones) = (sines(width), vec![1.0; head_dim]);
        let blocks = self.blocks.iter().map(|block| {
            let (first, second) = (&block.first, &block.second);
            let (attention, convolution) = (&block.attention, &block.convolution);
            let maps = [&attention.q, &attention.k, &attention.v, &attention.out];
            let [q, k, v, out] = maps.map(|map| Clamp::limits(map.clamp));
            if q[0] != k[0] || q[0] != v[0] {
                return None;
            }
            // What a query is multiplied by for the distances, and for the keys.
            let of_q = attention.q_scale.as_ref().unwrap_or(&ones);
            let of_k = attention.k_scale.as_ref().unwrap_or(&ones);
            let far: Vec<f32> = of_q.iter().map(|by| q_scale * by).collect();
            let near: Vec<f32> = far.iter().zip(of_k).map(|(q, k)| q * k_scale * k).collect();
            let shift = vec![0.0; width];
            let (taps, bias) = convolution.depthwise.scaled(&vec![1.0; width], &shift);
            Some(BlockWeights {
                norms: [attention.norm.as_ref(), Some(&second.norm)],
                q: &attention.q.linear,
                k: &attention.k.linear,
                v: &attention.v.linear,
                out: &attention.out.linear,
                qk_gains: [None, None],
                up: &second.up.linear,
                gate: None,
                down: &second.down.linear,
                after: [
                    attention.post.as_deref().map(Scaled::Norm),
                    Some(second.after()),
                ],
                limits: Some(Limits {
                    heads: q[0],
                    q: q[1],
                    k: k[1],
                    v: v[1],
                    attended: out[0],
                    out: out[1],
                    ..second.limits()
                }),
                conformer: Some(ConformerWeights {
                    first: HalfWeights {
                        norm: &first.norm,
                        gate: None,
                        up: &first.up.linear,
                        down: &first.down.linear,
                        after: Some(first.after()),
                        limits: Some(first.limits()),
                    },
                    distances: Some(Distances {
                        meets: [
                            near.repeat(self.heads),
                            shift.clone(),
                            far.repeat(self.heads),
                            shift,
                        ],
                        rows: DistanceRows::Given {
                            rows: Cow::Owned(attention.far(projector, &sines)?),
                            width,
                            zero: PAST,
                        },
                        cap: Some(SOFTCAP),
                    }),
                    convolution: ConvolutionWeights {
                        norm: &convolution.norm,
                        gated: &convolution.pw1.linear,
                        taps,
                        before: convolution.depthwise.across() - 1,
                        bias: Some(bias),
                        normed: convolution.after.as_deref(),
                        out: &convolution.pw2.linear,
                        after: None,
                        limits: Some([
                            Clamp::limits(convolution.pw1.clamp),
                            Clamp::limits(convolution.pw2.clamp),
                        ]),
                    },
                    last: block.out_norm.as_ref(),
                }),
            })
        });
        Some(Described {
            shape: BlocksShape {
                width,
                heads: self.heads,
                kv_heads: self.heads,
                head_dim,
                layer_norm: false,
                eps: EPS,
                value_norm: false,
                score_scale: 1.0,
                alibi: 0.0,
                norms_stay: false,
                activation: model::Activation::Silu,
                sines: None,
            },
            turns: Turns::None,
            front,
            blocks: blocks.collect::<Option<Vec<_>>>()?,
            ends: Vec::new(),
        })
    }

    /// What all numbers of the queries and of the keys are multiplied by. Gemma 4 scales its
    /// keys too, Gemma 3n not.
    fn scales(&self) -> (f32, f32) {
        let head_dim = self.width / self.heads;
        let q_scale = (1.0f32 / (head_dim as f32).sqrt()) / 2.0f32.ln();
        let k_scale = match self.three_n {
            Some(_) => 1.0,
            None => (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln(),
        };
        (q_scale, k_scale)
    }

    /// Half a network, added at half its weight.
    fn half(&self, projector: &Projector, net: &HalfNetwork, x: &mut [f32]) {
        let d = self.width;
        let mut normed = x.to_vec();
        vit::rms_norm_rows(projector, &mut normed, d, Some(&net.norm.gain), EPS);
        let mut up = net.up.apply(projector, &normed, d);
        vit::activate(projector, Activation::Silu, &mut up);
        let mut down = net.down.apply(projector, &up, net.up.linear.rows);
        if let Some(post) = &net.post {
            vit::rms_norm_rows(projector, &mut down, d, Some(post), EPS);
        }
        vit::add_scaled(projector, x, &down, 0.5);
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
            vit::rms_norm_rows(projector, &mut normed, d, Some(&norm.gain), EPS);
        }
        let mut q = att.q.apply(projector, &normed, d);
        let mut k = att.k.apply(projector, &normed, d);
        let v = att.v.apply(projector, &normed, d);
        let (q_scale, k_scale) = self.scales();
        for (values, scale, dims) in [
            (&mut q, q_scale, &att.q_scale),
            (&mut k, k_scale, &att.k_scale),
        ] {
            vit::in_pieces(projector, values, d, &|_, row| {
                row.iter_mut().for_each(|value| *value *= scale);
                if let Some(dims) = dims {
                    for head in row.chunks_mut(head_dim) {
                        head.iter_mut().zip(dims).for_each(|(v, by)| *v *= by);
                    }
                }
            });
        }
        let relative = att.far(projector, sines);
        // A masked first row is left out on both sides.
        let skipped = usize::from(masked) * d;
        let (q, k, v) = (&q[skipped..], &k[skipped..], &v[skipped..]);
        let kernels = projector.kernels();
        let near = |head: usize, query: usize, key: usize, scores: &mut [f32]| {
            let at = head * head_dim;
            let row = &q[query * d + at..][..head_dim];
            for (slot, score) in scores.iter_mut().enumerate() {
                if let Some(relative) = &relative {
                    let far = PAST - (query - key - slot);
                    *score += kernels.dot(row, &relative[far * d + at..][..head_dim]);
                }
                *score = tanh_approx(*score / SOFTCAP) * SOFTCAP;
            }
        };
        let mut attended = vec![0.0f32; n * d];
        vit::attend_band(
            projector,
            q,
            k,
            v,
            (heads, n - usize::from(masked)),
            (self.keys - 1, 0),
            1.0,
            Some(&near),
            &mut attended[skipped..],
        );
        let mut out = att.out.apply(projector, &attended, d);
        if let Some(post) = &att.post {
            vit::rms_norm_rows(projector, &mut out, d, Some(post), EPS);
        }
        vit::add_all(projector, x, &out);
    }

    /// The convolution module over `n` rows.
    fn convolve(&self, projector: &Projector, conv: &Convolution, x: &mut [f32], n: usize) {
        let d = self.width;
        let mut normed = x.to_vec();
        vit::rms_norm_rows(projector, &mut normed, d, Some(&conv.norm.gain), EPS);
        let doubled = conv.pw1.apply(projector, &normed, d);
        let gated = vit::glu(projector, &doubled, d);
        // Each channel over the rows just before each and the row.
        let walk = Walk::over_time(n, conv.depthwise.across() - 1);
        let mut y = conv.depthwise.apply(projector, &gated, (n, 1), walk);
        if let Some(after) = &conv.after {
            vit::rms_norm_rows(projector, &mut y, d, Some(after), EPS);
        }
        vit::activate(projector, Activation::Silu, &mut y);
        let out = conv.pw2.apply(projector, &y, d);
        vit::add_all(projector, x, &out);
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
    use crate::media::conformers::tests::{Writer, same_on_card};
    use crate::tensor::TensorType;
    use crate::testing::Rng;

    /// Bands of the tiny encoders' spectrograms.
    const BANDS: usize = 16;

    /// A tiny encoder with random weights, Gemma 4's with clamps that each change some of the
    /// numbers, or Gemma 3n's. `dims` has the width of its rows, its heads and the width of
    /// its networks.
    fn tiny(kind: &str, (width, heads, n_ff): (usize, usize, usize), ty: TensorType) -> Projector {
        let mut file = Writer::new(
            kind,
            &[
                ("embedding_length", width),
                ("feed_forward_length", n_ff),
                ("block_count", 2),
                ("attention.head_count", heads),
                ("num_mel_bins", BANDS),
            ],
        );
        let (three_n, gains, channels) = (kind == "gemma3na", (0.5, 1.5), 8);
        for (number, inputs) in [(0, 1), (1, channels)] {
            let name = format!("a.conv1d.{number}");
            let dims = [3, 3, inputs, channels];
            file.floats(&format!("{name}.weight"), &dims, (-0.6, 0.6));
            file.floats(&format!("{name}.norm.weight"), &[channels], gains);
        }
        let (input, read) = ("a.input_projection", BANDS / 4 * channels);
        file.plain_map(input, (read, width), TensorType::F32);
        for block in 0..2 {
            let name = |part: &str| format!("a.blk.{block}.{part}");
            for (map, cols, rows, limits) in [
                ("ffn_up", width, n_ff, (1.25, 2.0)),
                ("ffn_down", n_ff, width, (1.0, 1.75)),
                ("attn_q", width, width, (1.5, 2.0)),
                ("attn_k", width, width, (1.5, 1.75)),
                ("attn_v", width, width, (1.5, 1.5)),
                ("attn_out", width, width, (0.75, 1.0)),
                ("conv_pw1", width, 2 * width, (1.5, 1.75)),
                ("conv_pw2", width, width, (1.0, 1.5)),
                ("ffn_up_1", width, n_ff, (1.5, 1.75)),
                ("ffn_down_1", n_ff, width, (1.25, 1.5)),
            ] {
                file.plain_map(&name(map), (cols, rows), ty);
                if !three_n {
                    file.clamps(&name(map), limits);
                }
            }
            let (far, norms) = match three_n {
                true => ("linear_pos", ["ln1", "ln2", "layer_pre_norm"]),
                false => ("attn_k_rel", ["attn_pre_norm", "attn_post_norm", "ln2"]),
            };
            file.plain_map(&name(far), (width, width), ty);
            file.floats(&name("per_dim_scale.weight"), &[width / heads], gains);
            let others = ["ffn_norm", "ffn_post_norm", "ffn_norm_1", "ffn_post_norm_1"];
            for norm in norms
                .iter()
                .chain(&others)
                .chain(&["conv_norm", "norm_conv"])
            {
                file.floats(&name(&format!("{norm}.weight")), &[width], gains);
            }
            file.floats(&name("conv_dw.weight"), &[5, width], (-0.5, 0.5));
        }
        let after = match three_n {
            true => {
                file.floats("mm.a.embedding.weight", &[width, 3], (-1.0, 1.0));
                file.floats("mm.a.hard_emb_norm.weight", &[width], gains);
                file.floats("mm.a.soft_emb_norm.weight", &[width], gains);
                width
            }
            false => {
                file.map("a.pre_encode.out", (width, 96), ty);
                96
            }
        };
        file.plain_map("mm.a.input_projection", (after, 48), TensorType::F32);
        file.projector()
    }

    #[test]
    fn bands_of_lines_make_what_all_at_once_do() {
        for kind in ["gemma4a", "gemma3na"] {
            let projector = tiny(kind, (64, 2, 128), TensorType::F16);
            let encoder = Gemma4Audio::bind(&projector).unwrap();
            // Of two frames to several bands, with any rest of four.
            for frames in (2..12).chain(60..68) {
                let x = Rng(frames as u64).floats(frames * BANDS, -2.0, 2.0);
                let (mut want, mut sides) = (x.clone(), (BANDS, frames));
                for index in 0..2 {
                    let walk = Walk {
                        stride: 2,
                        before: (1, usize::from(kind == "gemma4a")),
                        out: (sides.0.div_ceil(2), sides.1.div_ceil(2)),
                    };
                    let places = walk.out.0 * walk.out.1;
                    let channels = encoder.subsample[index].conv.kernels.rows;
                    let mut out = vec![0.0; places * channels];
                    let from = (&want[..], sides);
                    encoder.convolved(&projector, index, from, walk, &mut Vec::new(), &mut out);
                    (want, sides) = (out, walk.out);
                }
                let (got, time) = encoder.subsampled(&projector, x, frames);
                assert_eq!((time, got.len()), (sides.1, want.len()), "{kind} {frames}");
                for (index, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!((got - want).abs() < 1e-5, "{kind} {frames}: {index}");
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_card_computes_what_the_cpu_does() {
        for (kind, dims, ty) in [
            ("gemma4a", (64, 4, 300), TensorType::F16),
            ("gemma4a", (256, 2, 1024), TensorType::Q8_0),
            ("gemma3na", (64, 2, 128), TensorType::F16),
            ("gemma3na", (256, 8, 512), TensorType::Q4K),
        ] {
            // The first row of a sound that Gemma 3n reads may be in the padding.
            for masked in [false, true] {
                if masked && kind == "gemma4a" {
                    continue;
                }
                let encoder = Gemma4Audio::bind(&tiny(kind, dims, ty)).unwrap();
                same_on_card(
                    &format!("{kind} {dims:?} in {ty:?}, {masked}"),
                    &|| tiny(kind, dims, ty),
                    &encoder.card,
                    &|projector, count| {
                        let frames = 4 * count;
                        let x = Rng(count as u64).floats(frames * BANDS, -2.0, 2.0);
                        encoder.rows(projector, x, frames, masked)
                    },
                );
            }
        }
    }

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
