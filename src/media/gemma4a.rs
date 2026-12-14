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

use std::sync::Arc;

use super::vit::{self, Clamp};
use super::{Kind, Projector};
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

/// Gemma 4's encoder of sounds.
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

impl Gemma4Audio {
    pub fn bind(projector: &Projector) -> Result<Gemma4Audio> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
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
        let input = Map::bind(projector, "a.input_projection", width, freq * inputs)?;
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
            let attention = Attention {
                norm: match optional(&name("attn_pre_norm.weight"), width)? {
                    Some(norm) => Some(norm),
                    None => optional(&name("ln1.weight"), width)?,
                },
                q: Map::bind(projector, &name("attn_q"), width, width)?,
                k: Map::bind(projector, &name("attn_k"), width, width)?,
                v: Map::bind(projector, &name("attn_v"), width, width)?,
                out: Map::bind(projector, &name("attn_out"), width, width)?,
                q_scale: optional(&name("per_dim_scale.weight"), head_dim)?,
                k_scale: optional(&name("per_dim_k_scale.weight"), head_dim)?,
                relative: match file.tensor(&name("attn_k_rel.weight")) {
                    Some(_) => Some(projector.linear(&name("attn_k_rel"), width, width)?),
                    None => None,
                },
                post: optional(&name("attn_post_norm.weight"), width)?,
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
                out_norm: optional(&name("ln2.weight"), width)?,
            });
        }
        let out = match file.tensor("a.pre_encode.out.weight") {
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
        let subsample: [Subsample; 2] = subsample
            .try_into()
            .map_err(|_| Error::format("the sound has not two convolutions"))?;
        Ok(Gemma4Audio {
            mel: MagnitudeMel::new(FFT, WINDOW, HOP, filters, 0.001),
            bands,
            subsample,
            input,
            blocks,
            width,
            heads,
            soft_norm: optional("mm.a.soft_emb_norm.weight", after)?,
            out,
            projection,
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
            let frames = frames_of(piece.len());
            if frames == 0 {
                continue;
            }
            // 160 samples of silence before the sound, and zeros after it.
            let mut padded = vec![0.0f32; WINDOW / 2];
            padded.extend_from_slice(piece);
            let mel = self.mel.frames(&padded, frames);
            let rows = self.rows(projector, &mel, frames);
            let id = id ^ (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            out.push(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?));
        }
        if out.is_empty() {
            return Err(Error::invalid("the sound is too short to hear"));
        }
        Ok(out)
    }

    /// The rows of a spectrogram of `frames` frames, band after band.
    fn rows(&self, projector: &Projector, mel: &[f32], frames: usize) -> Vec<f32> {
        // Frames as lines of bands, one channel.
        let (mut time, mut freq, mut channels) = (frames, self.bands, 1);
        let mut x = vec![0.0f32; time * freq];
        for band in 0..freq {
            for frame in 0..time {
                x[frame * freq + band] = mel[band * frames + frame];
            }
        }
        for conv in &self.subsample {
            let (out_time, out_freq) = ((time - 1) / 2 + 1, (freq - 1) / 2 + 1);
            let cols = channels * 9;
            let mut patches = vec![0.0f32; out_time * out_freq * cols];
            for ot in 0..out_time {
                for of in 0..out_freq {
                    let row = &mut patches[(ot * out_freq + of) * cols..][..cols];
                    for kt in 0..3 {
                        // One frame of silence before the sound and one after.
                        let t = (2 * ot + kt).wrapping_sub(1);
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
            self.attend(projector, &block.attention, &relative_rows, &mut h, n);
            self.convolve(projector, &block.convolution, &mut h, n);
            self.half(projector, &block.second, &mut h);
            if let Some(norm) = &block.out_norm {
                for row in h.chunks_mut(d) {
                    vit::rms_norm(row, norm, EPS);
                }
            }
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
        match &self.projection {
            Some(map) => map.apply(projector, &h, cols),
            None => h,
        }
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
    fn attend(
        &self,
        projector: &Projector,
        att: &Attention,
        sines: &[f32],
        x: &mut [f32],
        n: usize,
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
        let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();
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
        let mut scores = [0.0f32; PAST];
        for query in 0..n {
            let first = (query + 1).saturating_sub(PAST);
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
