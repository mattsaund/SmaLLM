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

use super::convolve::{Depthwise, Subsampling, Walk, rows_of_bands};
use super::vit::{self, Activation};
use super::{Kind, Projector};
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

/// How a block mixes its rows.
enum Mixer {
    /// LFM2's short convolution: a map to `b`, `c` and `x`, the causal
    /// depthwise convolution, and the map back.
    Conv {
        into: Linear,
        kernel: Depthwise,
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
    subsampling: Subsampling,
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
        let subsampling = Subsampling::bind(projector)?;
        let channels = subsampling.channels();
        let freq = bands.div_ceil(2).div_ceil(2).div_ceil(2);
        let input = projector.linear("a.pre_encode.out", width, freq * channels)?;
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("a.blk.{index}.{part}");
            let mixer = match file.tensor(&name("conv_dw.weight")) {
                Some(tensor) => {
                    let taps = tensor.dims.first().copied().unwrap_or(0);
                    Mixer::Conv {
                        into: projector.linear(&name("conv_pw1"), 3 * width, width)?,
                        kernel: Depthwise::bind(projector, &name("conv_dw"), width, (taps, 1))?,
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
            subsampling,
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
        // Bands as lines of frames, as the spectrogram comes.
        let sides = (frames, self.bands);
        let (x, (n, freq)) = self
            .subsampling
            .apply(projector, mel, sides, Activation::Silu);
        let c = self.subsampling.channels();
        let flat = rows_of_bands(projector, &x, (n, freq), c, |t, band| band * n + t);
        let d = self.width;
        let mut h = vec![0.0f32; n * d];
        vit::multiply(projector, &flat, freq * c, &mut [(&self.input, &mut h)]);
        for block in &self.blocks {
            let mut normed = h.clone();
            vit::rms_norm_rows(projector, &mut normed, d, Some(&block.first_norm), self.eps);
            let mixed = match &block.mixer {
                Mixer::Conv { into, kernel, out } => {
                    self.short_conv(projector, &normed, into, kernel, out)
                }
                Mixer::Attention {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                } => self.attend(projector, &normed, [q, k, v, out], [q_norm, k_norm]),
            };
            vit::add_all(projector, &mut h, &mixed);
            let mut normed = h.clone();
            vit::rms_norm_rows(
                projector,
                &mut normed,
                d,
                Some(&block.second_norm),
                self.eps,
            );
            let n_ff = block.up.rows;
            let (mut gates, mut ups) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
            vit::multiply(
                projector,
                &normed,
                d,
                &mut [(&block.gate, &mut gates), (&block.up, &mut ups)],
            );
            vit::gate(projector, Activation::Silu, &mut gates, &ups);
            let mut net = vec![0.0f32; n * d];
            vit::multiply(projector, &gates, n_ff, &mut [(&block.down, &mut net)]);
            vit::add_all(projector, &mut h, &net);
        }
        vit::rms_norm_rows(projector, &mut h, d, Some(&self.post_norm), self.eps);
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, &h, &self.norm, PROJECTOR_EPS, &mut normed);
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; n * hidden];
        vit::multiply(projector, &normed, d, &mut [(&self.up, &mut up)]);
        vit::activate(projector, Activation::GeluErf, &mut up);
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
        kernel: &Depthwise,
        out: &Linear,
    ) -> Vec<f32> {
        let d = self.width;
        let n = x.len() / d;
        let mut bcx = vec![0.0f32; n * 3 * d];
        vit::multiply(projector, x, d, &mut [(into, &mut bcx)]);
        let mut bx = vec![0.0f32; n * d];
        vit::in_pieces(projector, &mut bx, d, &|t, row| {
            let (b, rest) = bcx[t * 3 * d..][..3 * d].split_at(d);
            for ((value, b), x) in row.iter_mut().zip(b).zip(&rest[d..]) {
                *value = b * x;
            }
        });
        // Each row and the rows just before it.
        let walk = Walk::over_time(n, kernel.across() - 1);
        let mut mixed = kernel.apply(projector, &bx, (n, 1), walk);
        vit::in_pieces(projector, &mut mixed, d, &|t, row| {
            let c = &bcx[(3 * t + 1) * d..][..d];
            row.iter_mut().zip(c).for_each(|(value, c)| *value *= c);
        });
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
            vit::rms_norm_rows(projector, values, head_dim, Some(gains), self.eps);
        }
        // NEOX's rope by each row's place, as ggml computes the angles.
        let step = ROPE_BASE.powf(-2.0 / head_dim as f32);
        let mut rope = Vec::with_capacity(n * head_dim);
        for place in 0..n {
            let mut theta = place as f32;
            for _ in 0..head_dim / 2 {
                rope.extend([theta.cos(), theta.sin()]);
                theta *= step;
            }
        }
        vit::rotate(projector, &mut q, d, &rope, head_dim);
        vit::rotate(projector, &mut k, kv, &rope, head_dim);
        // Each row sees itself and the rows of the window before it.
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; n * d];
        vit::attend_band(
            projector,
            &q,
            &k,
            &v,
            (self.heads, n),
            (self.window - 1, 0),
            scale,
            None,
            &mut attended,
        );
        let mut result = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(out_map, &mut result)]);
        result
    }
}
