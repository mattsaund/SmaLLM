//! LFM3's encoder of sounds (`lfm3a`), as llama.cpp's `mtmd` runs it.
//!
//! The sound, padded with silence after it to whole frames, makes a
//! spectrogram of frames of 400 samples with a periodic Hann window, 160
//! apart, the powers summed into 128 bands of Slaney's mel scale, their
//! logs of ten, and `(log + 4) / 4` of each. All of it is read at once.
//!
//! A convolution of 3 by 3 and stride 2 over time and bands, then two pairs
//! of a depthwise one of stride 2 and one of 1 by 1, each pair followed by
//! SiLU, make a row of every eight frames, and a map makes it the encoder's
//! width. The blocks take turns as LFM2's do: causal short convolutions
//! (`c * conv(b * x)`), and attention with grouped keys and values, norms of
//! each head's queries and keys and NEOX's rope, to the row and the 31 rows
//! before it. Each block ends in a SwiGLU network. An RMS norm, a layer norm
//! and a GELU network make the language model's rows.

use std::sync::Arc;

use super::vision::read_row;
use super::whisper::gelu_exact;
use super::{Kind, Projector, vit};
use crate::audio::mel::{MagnitudeMel, Scale, hann, mel_filters};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media, Norm};

/// The frames of the spectrogram.
const FRAME: usize = 400;
const HOP: usize = 160;

/// The base of the rotary angles, which llama.cpp checks.
const ROPE_BASE: f32 = 1_000_000.0;

/// The epsilon of the projector's layer norm.
const PROJECTOR_EPS: f32 = 1e-5;

/// A depthwise convolution of 3 by 3 with a bias: nine weights a channel,
/// a line of the kernel (a band) after another.
struct Depthwise {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

/// How a block mixes its rows.
enum Mixer {
    /// LFM2's short convolution: a map to `b`, `c` and `x`, the causal
    /// depthwise kernel of `taps` weights a channel, and the map back.
    Conv {
        into: Linear,
        kernel: Vec<f32>,
        taps: usize,
        out: Linear,
    },
    /// Attention to a window of the rows before each.
    Attention {
        q: Linear,
        k: Linear,
        v: Linear,
        out: Linear,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

/// One block.
struct Block {
    first_norm: Vec<f32>,
    mixer: Mixer,
    second_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// LFM3's encoder of sounds.
pub(crate) struct Lfm3Audio {
    mel: MagnitudeMel,
    bands: usize,
    first: Linear,
    channels: usize,
    pairs: [(Depthwise, Linear); 2],
    input: Linear,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    eps: f32,
    post_norm: Vec<f32>,
    norm: Norm,
    up: Linear,
    down: Linear,
}

/// The frames of `samples` samples, padded after them to whole frames.
fn frames_of(samples: usize) -> usize {
    let padded = match samples > FRAME {
        true => samples + (HOP - (samples - FRAME) % HOP) % HOP,
        false => FRAME,
    };
    (padded - FRAME) / HOP + 1
}

/// How many rows [`Lfm3Audio::encode`] makes of `samples` samples.
pub(crate) fn rows_for(samples: usize) -> usize {
    frames_of(samples).div_ceil(2).div_ceil(2).div_ceil(2)
}

impl Lfm3Audio {
    pub fn bind(projector: &Projector) -> Result<Lfm3Audio> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let bands = file.get_usize("clip.audio.num_mel_bins").unwrap_or(128);
        let (width, heads) = (settings.width, settings.heads);
        let kv_heads = file
            .get_usize("clip.audio.attention.head_count_kv")
            .unwrap_or(heads);
        if heads == 0 || kv_heads == 0 || width % heads != 0 || heads % kv_heads != 0 {
            return Err(Error::format("the heads do not divide the width"));
        }
        let window = file
            .get_usize("clip.audio.window_size")
            .filter(|&window| window > 0)
            .ok_or_else(|| Error::format("the sound's attention has no window"))?;
        let head_dim = width / heads;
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
            let mixer = match file.tensor(&name("conv_dw.weight")) {
                Some(tensor) => {
                    let taps = tensor.dims.first().copied().unwrap_or(0);
                    let matrix = vit::matrix_of(projector, &name("conv_dw.weight"), width)?.matrix;
                    let mut kernel = vec![0.0f32; width * taps];
                    for (channel, row) in kernel.chunks_mut(taps).enumerate() {
                        read_row(file.mapping(), &matrix, channel, row);
                    }
                    Mixer::Conv {
                        into: projector.linear(&name("conv_pw1"), 3 * width, width)?,
                        kernel,
                        taps,
                        out: projector.linear(&name("conv_pw2"), width, width)?,
                    }
                }
                None => {
                    let kv = kv_heads * head_dim;
                    Mixer::Attention {
                        q: projector.linear(&name("attn_q"), width, width)?,
                        k: projector.linear(&name("attn_k"), kv, width)?,
                        v: projector.linear(&name("attn_v"), kv, width)?,
                        out: projector.linear(&name("attn_out"), width, width)?,
                        q_norm: projector.vector(&name("attn_q_norm.weight"), head_dim)?,
                        k_norm: projector.vector(&name("attn_k_norm.weight"), head_dim)?,
                    }
                }
            };
            let n_ff = rows(&name("ffn_up.weight"))?;
            blocks.push(Block {
                first_norm: projector.vector(&name("ln1.weight"), width)?,
                mixer,
                second_norm: projector.vector(&name("ln2.weight"), width)?,
                gate: projector.linear(&name("ffn_gate"), n_ff, width)?,
                up: projector.linear(&name("ffn_up"), n_ff, width)?,
                down: projector.linear(&name("ffn_down"), width, n_ff)?,
            });
        }
        let hidden = rows("mm.a.mlp.1.weight")?;
        let output = rows("mm.a.mlp.3.weight")?;
        let filters = mel_filters(bands, FRAME, 16_000, Scale::Slaney, true);
        let mel = MagnitudeMel::of_power(FRAME, &hann(FRAME, true), HOP, filters, 1e-12)
            .clamped()
            .log10();
        Ok(Lfm3Audio {
            mel,
            bands,
            first,
            channels,
            pairs,
            input,
            blocks,
            width,
            heads,
            kv_heads,
            window,
            eps: settings.eps,
            post_norm: projector.vector("a.post_ln.weight", width)?,
            norm: projector.norm("mm.a.mlp.0", width)?,
            up: projector.linear("mm.a.mlp.1", hidden, width)?,
            down: projector.linear("mm.a.mlp.3", output, hidden)?,
        })
    }

    /// The width of the rows it makes.
    pub fn output(&self) -> usize {
        self.down.rows
    }

    /// The media of a sound at 16 kHz: all of it at once.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        if samples.is_empty() {
            return Err(Error::invalid("the sound has no samples"));
        }
        let frames = frames_of(samples.len());
        let mut mel = self.mel.frames(samples, frames);
        mel.iter_mut()
            .for_each(|value| *value = (*value + 4.0) / 4.0);
        let rows = self.rows(projector, &mel, frames);
        Ok(Arc::new(Media::new(rows, self.output(), Layout::Line, id)?))
    }

    /// The rows of a spectrogram of `frames` frames, band after band.
    fn rows(&self, projector: &Projector, mel: &[f32], frames: usize) -> Vec<f32> {
        let c = self.channels;
        // Places of time and band, channels together, into the first
        // convolution: a frame of silence on either side in time, a band on
        // either side in frequency.
        let (time, freq) = (frames, self.bands);
        let (out_time, out_freq) = ((time - 1) / 2 + 1, (freq - 1) / 2 + 1);
        let mut patches = vec![0.0f32; out_time * out_freq * 9];
        for ot in 0..out_time {
            for of in 0..out_freq {
                let row = &mut patches[(ot * out_freq + of) * 9..][..9];
                for kf in 0..3 {
                    let f = (2 * of + kf).wrapping_sub(1);
                    if f >= freq {
                        continue;
                    }
                    for kt in 0..3 {
                        let t = (2 * ot + kt).wrapping_sub(1);
                        if t < time {
                            row[kf * 3 + kt] = mel[f * frames + t];
                        }
                    }
                }
            }
        }
        let silu = |value: f32| value / (1.0 + (-value).exp());
        let mut x = vec![0.0f32; out_time * out_freq * c];
        vit::multiply(projector, &patches, 9, &mut [(&self.first, &mut x)]);
        x.iter_mut().for_each(|value| *value = silu(*value));
        let (mut time, mut freq) = (out_time, out_freq);
        for (dw, pw) in &self.pairs {
            let (t2, f2) = ((time - 1) / 2 + 1, (freq - 1) / 2 + 1);
            let mut y = vec![0.0f32; t2 * f2 * c];
            for ot in 0..t2 {
                for of in 0..f2 {
                    let out = &mut y[(ot * f2 + of) * c..][..c];
                    out.copy_from_slice(&dw.bias);
                    for kf in 0..3 {
                        let f = (2 * of + kf).wrapping_sub(1);
                        if f >= freq {
                            continue;
                        }
                        for kt in 0..3 {
                            let t = (2 * ot + kt).wrapping_sub(1);
                            if t >= time {
                                continue;
                            }
                            let input = &x[(t * freq + f) * c..][..c];
                            let tap = kf * 3 + kt;
                            for (channel, (out, value)) in out.iter_mut().zip(input).enumerate() {
                                *out += dw.weights[channel * 9 + tap] * value;
                            }
                        }
                    }
                }
            }
            let mut z = vec![0.0f32; t2 * f2 * c];
            vit::multiply(projector, &y, c, &mut [(pw, &mut z)]);
            z.iter_mut().for_each(|value| *value = silu(*value));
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
        for block in &self.blocks {
            let mut normed = h.clone();
            for row in normed.chunks_mut(d) {
                vit::rms_norm(row, &block.first_norm, self.eps);
            }
            let mixed = match &block.mixer {
                Mixer::Conv {
                    into,
                    kernel,
                    taps,
                    out,
                } => self.short_conv(projector, &normed, into, kernel, *taps, out),
                Mixer::Attention {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                } => self.attend(projector, &normed, [q, k, v, out], [q_norm, k_norm]),
            };
            vit::add(&mut h, &mixed);
            let mut normed = h.clone();
            for row in normed.chunks_mut(d) {
                vit::rms_norm(row, &block.second_norm, self.eps);
            }
            let n_ff = block.up.rows;
            let (mut gates, mut ups) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
            vit::multiply(
                projector,
                &normed,
                d,
                &mut [(&block.gate, &mut gates), (&block.up, &mut ups)],
            );
            for (row, by) in gates.chunks_mut(n_ff).zip(ups.chunks(n_ff)) {
                projector.kernels().silu_mul(row, by);
            }
            let mut net = vec![0.0f32; n * d];
            vit::multiply(projector, &gates, n_ff, &mut [(&block.down, &mut net)]);
            vit::add(&mut h, &net);
        }
        for row in h.chunks_mut(d) {
            vit::rms_norm(row, &self.post_norm, self.eps);
        }
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, &h, &self.norm, PROJECTOR_EPS, &mut normed);
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; n * hidden];
        vit::multiply(projector, &normed, d, &mut [(&self.up, &mut up)]);
        up.iter_mut().for_each(|value| *value = gelu_exact(*value));
        let mut out = vec![0.0f32; n * self.down.rows];
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut out)]);
        out
    }

    /// LFM2's short convolution, causal, over the rows of `x`.
    fn short_conv(
        &self,
        projector: &Projector,
        x: &[f32],
        into: &Linear,
        kernel: &[f32],
        taps: usize,
        out: &Linear,
    ) -> Vec<f32> {
        let d = self.width;
        let n = x.len() / d;
        let mut bcx = vec![0.0f32; n * 3 * d];
        vit::multiply(projector, x, d, &mut [(into, &mut bcx)]);
        let mut bx = vec![0.0f32; n * d];
        for (row, parts) in bx.chunks_mut(d).zip(bcx.chunks(3 * d)) {
            for (i, value) in row.iter_mut().enumerate() {
                *value = parts[i] * parts[2 * d + i];
            }
        }
        let mut mixed = vec![0.0f32; n * d];
        for t in 0..n {
            for channel in 0..d {
                let weights = &kernel[channel * taps..(channel + 1) * taps];
                let mut sum = 0.0f32;
                for (tap, weight) in weights.iter().enumerate() {
                    let back = taps - 1 - tap;
                    if t >= back {
                        sum += weight * bx[(t - back) * d + channel];
                    }
                }
                mixed[t * d + channel] = bcx[t * 3 * d + d + channel] * sum;
            }
        }
        let mut result = vec![0.0f32; n * d];
        vit::multiply(projector, &mixed, d, &mut [(out, &mut result)]);
        result
    }

    /// Attention of each row to itself and the rows before it in the window.
    fn attend(
        &self,
        projector: &Projector,
        x: &[f32],
        [q_map, k_map, v_map, out_map]: [&Linear; 4],
        [q_norm, k_norm]: [&Vec<f32>; 2],
    ) -> Vec<f32> {
        let d = self.width;
        let n = x.len() / d;
        let head_dim = d / self.heads;
        let kv = self.kv_heads * head_dim;
        let (mut q, mut k, mut v) = (
            vec![0.0f32; n * d],
            vec![0.0f32; n * kv],
            vec![0.0f32; n * kv],
        );
        vit::multiply(
            projector,
            x,
            d,
            &mut [(q_map, &mut q), (k_map, &mut k), (v_map, &mut v)],
        );
        for (values, gains) in [(&mut q, q_norm), (&mut k, k_norm)] {
            for head in values.chunks_mut(head_dim) {
                vit::rms_norm(head, gains, self.eps);
            }
        }
        // NEOX's rope by each row's place, as ggml computes the angles.
        let half = head_dim / 2;
        let step = ROPE_BASE.powf(-2.0 / head_dim as f32);
        for (values, width) in [(&mut q, d), (&mut k, kv)] {
            for (place, row) in values.chunks_mut(width).enumerate() {
                let mut angles = Vec::with_capacity(half);
                let mut theta = place as f32;
                for _ in 0..half {
                    angles.push((theta.cos(), theta.sin()));
                    theta *= step;
                }
                for head in row.chunks_mut(head_dim) {
                    let (low, high) = head.split_at_mut(half);
                    for ((a, b), &(cos, sin)) in low.iter_mut().zip(high).zip(&angles) {
                        let (x0, x1) = (*a, *b);
                        *a = x0 * cos - x1 * sin;
                        *b = x0 * sin + x1 * cos;
                    }
                }
            }
        }
        let group = self.heads / self.kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; n * d];
        let mut scores = vec![0.0f32; self.window];
        for query in 0..n {
            let first = (query + 1).saturating_sub(self.window);
            for head in 0..self.heads {
                let kv_head = head / group;
                let qh = &q[query * d + head * head_dim..][..head_dim];
                let count = query + 1 - first;
                let mut top = f32::NEG_INFINITY;
                for (slot, key) in (first..=query).enumerate() {
                    let kh = &k[key * kv + kv_head * head_dim..][..head_dim];
                    scores[slot] = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    top = top.max(scores[slot]);
                }
                let mut sum = 0.0f32;
                for score in &mut scores[..count] {
                    *score = (*score - top).exp();
                    sum += *score;
                }
                let out = &mut attended[query * d + head * head_dim..][..head_dim];
                for (slot, key) in (first..=query).enumerate() {
                    let weight = scores[slot] / sum;
                    let vh = &v[key * kv + kv_head * head_dim..][..head_dim];
                    out.iter_mut()
                        .zip(vh)
                        .for_each(|(out, v)| *out += weight * v);
                }
            }
        }
        let mut result = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(out_map, &mut result)]);
        result
    }
}
