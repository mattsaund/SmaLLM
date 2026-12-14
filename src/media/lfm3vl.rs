//! LFM3's encoder of images (`lfm3vl`), as llama.cpp's `mtmd` runs it.
//!
//! The image keeps its shape, resized with torchvision's bicubic filter so
//! that its sides are whole squares of 2 by 2 patches of 16 pixels, as
//! Qwen3-VL's `smart_resize` sizes it. A convolution makes each patch a row,
//! through both of its kernels, one for each frame of a video, and an RMS
//! norm follows. No positions are added.
//!
//! The blocks take turns. Every other one mixes the rows with a gated
//! convolution: a map makes three rows of each, the first times the third
//! goes through a depthwise convolution of 3 by 3 over the image, and the
//! second times that is mapped back. The others are attention with grouped
//! keys and values, norms of each head's queries and keys, and a 2D rope by
//! the patch's line in the first half of each head's pairs and its column
//! in the second. Each block ends in a SwiGLU network.
//!
//! A layer norm, squares of 2 by 2 rows side by side and a GELU network
//! make the language model's rows, between `<|vision_start|>` and
//! `<|vision_end|>`.

use std::ops::Range;
use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::whisper::gelu_exact;
use super::{Kind, Projector, SharedOut, vit};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The base of the rotary angles, `vision_rope_theta`.
const ROPE_BASE: f32 = 1_000_000.0;

/// The epsilon of the projector's layer norm.
const PROJECTOR_EPS: f32 = 1e-6;

/// How a block mixes its rows.
enum Mixer {
    /// The gated convolution: a map to three rows, the depthwise kernel of
    /// 3 by 3, nine weights a channel line by line, and the map back.
    Conv {
        into: Linear,
        spatial: Option<Vec<f32>>,
        out: Linear,
    },
    /// Attention with grouped keys and values.
    Attention {
        q: Linear,
        k: Linear,
        v: Linear,
        out: Linear,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
    },
}

/// One block.
struct Block {
    first_norm: Norm,
    mixer: Mixer,
    second_norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// LFM3's encoder of images.
pub(crate) struct Lfm3Vision {
    common: Common,
    patches: PatchEmbedding,
    embedding_norm: Vec<f32>,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    kv_heads: usize,
    eps: f32,
    norm: Norm,
    up: Linear,
    down: Linear,
    min_pixels: usize,
    max_pixels: usize,
}

impl Lfm3Vision {
    pub fn bind(projector: &Projector) -> Result<Lfm3Vision> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let (width, heads) = (settings.width, settings.heads);
        let kv_heads = file
            .get_usize("clip.vision.attention.head_count_kv")
            .unwrap_or(heads);
        if heads == 0 || kv_heads == 0 || width % heads != 0 || heads % kv_heads != 0 {
            return Err(Error::format("the heads do not divide the width"));
        }
        let head_dim = width / heads;
        if head_dim % 4 != 0 {
            return Err(Error::format("a head is not two halves of pairs"));
        }
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        if merge != 2 {
            return Err(Error::unsupported("LFM3-VL with merges other than 2 by 2"));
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
        let mut patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        if file.tensor("v.patch_embd.weight.1").is_some() {
            patches = patches.with_second_frame(projector)?;
        }
        let mut blocks = Vec::with_capacity(settings.layers);
        for index in 0..settings.layers {
            let name = |part: &str| format!("v.blk.{index}.{part}");
            let mixer = match file.tensor(&name("conv2d_in_proj.weight")) {
                Some(_) => {
                    let spatial = match file.tensor(&name("conv2d_spatial.weight")) {
                        Some(_) => {
                            let matrix =
                                vit::matrix_of(projector, &name("conv2d_spatial.weight"), width)?
                                    .matrix;
                            if matrix.cols != 9 {
                                return Err(Error::format("the spatial convolution is not 3 by 3"));
                            }
                            let mut weights = vec![0.0f32; width * 9];
                            for (channel, row) in weights.chunks_mut(9).enumerate() {
                                read_row(file.mapping(), &matrix, channel, row);
                            }
                            Some(weights)
                        }
                        None => None,
                    };
                    Mixer::Conv {
                        into: projector.linear(&name("conv2d_in_proj"), 3 * width, width)?,
                        spatial,
                        out: projector.linear(&name("conv2d_out_proj"), width, width)?,
                    }
                }
                None => {
                    let kv = kv_heads * head_dim;
                    Mixer::Attention {
                        q: projector.linear(&name("attn_q"), width, width)?,
                        k: projector.linear(&name("attn_k"), kv, width)?,
                        v: projector.linear(&name("attn_v"), kv, width)?,
                        out: projector.linear(&name("attn_out"), width, width)?,
                        q_norm: optional(&name("attn_q_norm.weight"), head_dim)?,
                        k_norm: optional(&name("attn_k_norm.weight"), head_dim)?,
                    }
                }
            };
            let n_ff = rows(&name("ffn_up.weight"))?;
            blocks.push(Block {
                first_norm: projector.norm(&name("ln1"), width)?,
                mixer,
                second_norm: projector.norm(&name("ln2"), width)?,
                gate: projector.linear(&name("ffn_gate"), n_ff, width)?,
                up: projector.linear(&name("ffn_up"), n_ff, width)?,
                down: projector.linear(&name("ffn_down"), width, n_ff)?,
            });
        }
        let hidden = rows("mm.0.weight")?;
        let output = rows("mm.2.weight")?;
        // The pixels of the most and fewest merged squares, as llama.cpp
        // limits them.
        let area = common.patch_size * common.patch_size * 4;
        let min = file
            .get_usize("clip.vision.image_min_pixels")
            .unwrap_or(65_536);
        let max = file
            .get_usize("clip.vision.image_max_pixels")
            .unwrap_or(2_097_152);
        if min == 0 || max < min {
            return Err(Error::format("the image's pixel limits are not usable"));
        }
        Ok(Lfm3Vision {
            patches,
            embedding_norm: projector.vector("v.embedding_norm.weight", width)?,
            blocks,
            width,
            heads,
            kv_heads,
            eps: settings.eps,
            norm: projector.norm("mm.input_norm", width)?,
            up: projector.linear("mm.0", hidden, 4 * width)?,
            down: projector.linear("mm.2", output, hidden)?,
            min_pixels: min / area * area,
            max_pixels: (max / area).min(4096) * area,
            common,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let factor = 2 * patch;
        let (width, height) = smart_size(
            image.width(),
            image.height(),
            factor,
            self.min_pixels,
            self.max_pixels,
        );
        let resized = resize::resize_torch(image, width, height, Filter::Bicubic);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.width;
        for row in x.chunks_mut(d) {
            vit::rms_norm(row, &self.embedding_norm, self.eps);
        }
        let (across, down) = (width / patch, height / patch);
        let rope = vision_rope_angles(across, down, d / self.heads, ROPE_BASE);
        for block in &self.blocks {
            let mut h = rms_rows(&x, &block.first_norm, self.eps);
            h = match &block.mixer {
                Mixer::Conv { into, spatial, out } => {
                    self.gated_conv(projector, &h, into, spatial.as_deref(), out, across, down)
                }
                Mixer::Attention {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                } => self.attend(projector, &h, [q, k, v, out], [q_norm, k_norm], &rope),
            };
            vit::add(&mut x, &h);
            let h = rms_rows(&x, &block.second_norm, self.eps);
            let n = x.len() / d;
            let n_ff = block.up.rows;
            let (mut gates, mut ups) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
            vit::multiply(
                projector,
                &h,
                d,
                &mut [(&block.gate, &mut gates), (&block.up, &mut ups)],
            );
            for (row, by) in gates.chunks_mut(n_ff).zip(ups.chunks(n_ff)) {
                projector.kernels().silu_mul(row, by);
            }
            let mut net = vec![0.0f32; n * d];
            vit::multiply(projector, &gates, n_ff, &mut [(&block.down, &mut net)]);
            vit::add(&mut x, &net);
        }
        // The projector: a layer norm, squares of 2 by 2 rows side by side,
        // line by line, and a GELU network.
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.norm, PROJECTOR_EPS, &mut normed);
        let (out_across, out_down) = (across / 2, down / 2);
        let mut merged = vec![0.0f32; out_across * out_down * 4 * d];
        for (index, out) in merged.chunks_mut(4 * d).enumerate() {
            let (mx, my) = (index % out_across, index / out_across);
            for (slot, (dy, dx)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
                let at = ((2 * my + dy) * across + 2 * mx + dx) * d;
                out[slot * d..(slot + 1) * d].copy_from_slice(&normed[at..at + d]);
            }
        }
        let count = out_across * out_down;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &merged, 4 * d, &mut [(&self.up, &mut hidden)]);
        hidden
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut rows = vec![0.0f32; count * self.down.rows];
        let hidden_width = self.up.rows;
        vit::multiply(
            projector,
            &hidden,
            hidden_width,
            &mut [(&self.down, &mut rows)],
        );
        let layout = Layout::Grid {
            width: out_across,
            height: out_down,
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }

    /// The gated convolution of rows `x` of a grid `across` by `down`.
    #[allow(clippy::too_many_arguments)]
    fn gated_conv(
        &self,
        projector: &Projector,
        x: &[f32],
        into: &Linear,
        spatial: Option<&[f32]>,
        out: &Linear,
        across: usize,
        down: usize,
    ) -> Vec<f32> {
        let d = self.width;
        let n = x.len() / d;
        let mut triple = vec![0.0f32; n * 3 * d];
        vit::multiply(projector, x, d, &mut [(into, &mut triple)]);
        // The first part times the third, on the grid.
        let mut gated = vec![0.0f32; n * d];
        for (row, parts) in gated.chunks_mut(d).zip(triple.chunks(3 * d)) {
            for (i, value) in row.iter_mut().enumerate() {
                *value = parts[i] * parts[2 * d + i];
            }
        }
        let conv = match spatial {
            Some(weights) => {
                let mut conv = vec![0.0f32; n * d];
                let out_at = SharedOut(conv.as_mut_ptr());
                let gated = &gated;
                projector.pool().ranges(down, 1, &|lines: Range<usize>| {
                    for y in lines {
                        for xx in 0..across {
                            // SAFETY: each place is written by one thread.
                            let place = unsafe { out_at.slice((y * across + xx) * d, d) };
                            for ky in 0..3 {
                                let sy = (y + ky).wrapping_sub(1);
                                if sy >= down {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let sx = (xx + kx).wrapping_sub(1);
                                    if sx >= across {
                                        continue;
                                    }
                                    let input = &gated[(sy * across + sx) * d..][..d];
                                    let tap = ky * 3 + kx;
                                    for (c, (out, value)) in place.iter_mut().zip(input).enumerate()
                                    {
                                        *out += weights[c * 9 + tap] * value;
                                    }
                                }
                            }
                        }
                    }
                });
                conv
            }
            None => gated,
        };
        // The second part times the convolution, mapped back.
        let mut mixed = vec![0.0f32; n * d];
        for ((row, parts), conv) in mixed
            .chunks_mut(d)
            .zip(triple.chunks(3 * d))
            .zip(conv.chunks(d))
        {
            for (i, value) in row.iter_mut().enumerate() {
                *value = parts[d + i] * conv[i];
            }
        }
        let mut result = vec![0.0f32; n * d];
        vit::multiply(projector, &mixed, d, &mut [(out, &mut result)]);
        result
    }

    /// Attention with grouped keys and values, norms of the heads and the
    /// 2D rope.
    fn attend(
        &self,
        projector: &Projector,
        x: &[f32],
        [q_map, k_map, v_map, out_map]: [&Linear; 4],
        [q_norm, k_norm]: [&Option<Vec<f32>>; 2],
        rope: &[f32],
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
        for (values, norm) in [(&mut q, q_norm), (&mut k, k_norm)] {
            if let Some(gains) = norm {
                for head in values.chunks_mut(head_dim) {
                    vit::rms_norm(head, gains, self.eps);
                }
            }
        }
        // NEOX's layout over the whole head: pair `j` with `j + head_dim / 2`.
        let half = head_dim / 2;
        for (values, width) in [(&mut q, d), (&mut k, kv)] {
            for (row, angles) in values.chunks_mut(width).zip(rope.chunks(head_dim)) {
                for head in row.chunks_mut(head_dim) {
                    let (low, high) = head.split_at_mut(half);
                    for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks(2)) {
                        let (x0, x1) = (*a, *b);
                        *a = x0 * angle[0] - x1 * angle[1];
                        *b = x0 * angle[1] + x1 * angle[0];
                    }
                }
            }
        }
        // Each group of query heads reads its key and value head: repeated,
        // the shared attention of the encoders reads them as its own.
        let group = self.heads / self.kv_heads;
        let widen = |values: &[f32]| -> Vec<f32> {
            let mut wide = Vec::with_capacity(n * d);
            for row in values.chunks(kv) {
                for head in row.chunks(head_dim) {
                    for _ in 0..group {
                        wide.extend_from_slice(head);
                    }
                }
            }
            wide
        };
        let (k, v) = (widen(&k), widen(&v));
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; n * d];
        let whole = 0..n;
        let windows = std::slice::from_ref(&whole);
        vit::attend(
            projector,
            &q,
            &k,
            &v,
            self.heads,
            windows,
            scale,
            &mut attended,
        );
        let mut result = vec![0.0f32; n * d];
        vit::multiply(projector, &attended, d, &mut [(out_map, &mut result)]);
        result
    }
}

/// RMS norms of the rows of `x`, times the gains, plus the biases where
/// there are some.
fn rms_rows(x: &[f32], norm: &Norm, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    for row in out.chunks_mut(norm.gain.len()) {
        vit::rms_norm(row, &norm.gain, eps);
        if !norm.bias.is_empty() {
            vit::add(row, &norm.bias);
        }
    }
    out
}

/// The size Qwen3-VL's `smart_resize` gives an image, in double precision
/// with halves rounded to even: sides of whole multiples of `factor`, and
/// between `min` and `max` pixels.
fn smart_size(
    width: usize,
    height: usize,
    factor: usize,
    min: usize,
    max: usize,
) -> (usize, usize) {
    let (w, h, f) = (width as f64, height as f64, factor as f64);
    let mut h_bar = (h / f).round_ties_even() as usize * factor;
    let mut w_bar = (w / f).round_ties_even() as usize * factor;
    if h_bar * w_bar > max {
        let beta = (h * w / max as f64).sqrt();
        h_bar = (h / beta / f).floor() as usize * factor;
        w_bar = (w / beta / f).floor() as usize * factor;
    } else if h_bar * w_bar < min {
        let beta = (min as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as usize * factor;
        w_bar = (w * beta / f).ceil() as usize * factor;
    }
    (factor.max(w_bar), factor.max(h_bar))
}

/// The angles of each patch's rope, as ggml's vision rope computes them in
/// single precision at `base`: the first half of a head's pairs turn by the
/// patch's line and the second by its column, each half from the first
/// frequency, in NEOX's layout over the whole head.
pub(crate) fn vision_rope_angles(
    across: usize,
    down: usize,
    head_dim: usize,
    base: f32,
) -> Vec<f32> {
    let pairs = head_dim / 2;
    let scale = base.powf(-2.0 / pairs as f32);
    let mut out = Vec::with_capacity(across * down * head_dim);
    for index in 0..across * down {
        let (column, line) = ((index % across) as f32, (index / across) as f32);
        let (mut by_line, mut by_column) = (line, column);
        for pair in 0..pairs {
            let theta = match pair < pairs / 2 {
                true => by_line,
                false => by_column,
            };
            out.push(theta.cos());
            out.push(theta.sin());
            match pair < pairs / 2 {
                true => by_line *= scale,
                false => by_column *= scale,
            }
        }
    }
    out
}
