//! Gemma 3n's encoder of images (`gemma3nv`): MobileNetV5, as llama.cpp's
//! `mtmd` runs it.
//!
//! The image is padded to a square and resized to 768 pixels a side, its
//! pixels from 0 to 1. A convolutional network reads it in four stages, each
//! starting at half the size of the one before:
//!
//! - a stem, a convolution of 3 by 3, makes 64 channels at 384 by 384;
//! - edge residual blocks: a convolution of 3 by 3 that widens the
//!   channels, GELU, and one of 1 by 1 that narrows them;
//! - inverted residual blocks: an optional depthwise convolution, one of 1
//!   by 1 that widens, GELU, another depthwise one with GELU, and one of 1 by
//!   1 that narrows, with a scale on each channel;
//! - attention blocks, in the last two stages: every place's queries to
//!   one head of keys and values (multi-query attention), which the third
//!   stage reads at half the size.
//!
//! Every convolution is followed by an RMS norm over the channels of each
//! place, and a block adds its input where the shapes match. The ends of the
//! third and fourth stages are joined at 48 by 48, the fourth's repeated,
//! put through a network of 1 by 1, averaged in squares of 3 by 3 and
//! normalized: 256 rows. Those are scaled, normalized and projected into
//! the language model's embeddings, between `<start_of_image>` and
//! `<end_of_image>`.

use std::sync::Arc;

use super::convolve::{Conv, Depthwise, Walk};
use super::resize::{self, Filter};
use super::vision::{Common, media_id};
use super::vit::{self, Activation, Heads, Sight};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The epsilon of the norms.
const EPS: f32 = 1e-6;

/// The side of the grid of rows the encoder makes.
const OUTPUT_SIDE: usize = 16;

/// A feature map: `height` lines of `width` places of `channels` floats,
/// the channels of a place next to each other.
struct Features {
    width: usize,
    height: usize,
    channels: usize,
    data: Vec<f32>,
}

/// One of the network's blocks.
enum Block {
    Edge {
        expand: Conv,
        first: Option<Vec<f32>>,
        project: Linear,
        second: Option<Vec<f32>>,
    },
    Inverted {
        start: Option<(Depthwise, Option<Vec<f32>>)>,
        expand: Option<(Linear, Option<Vec<f32>>)>,
        middle: Option<(Depthwise, Option<Vec<f32>>)>,
        project: Option<(Linear, Option<Vec<f32>>)>,
        scale: Option<Vec<f32>>,
    },
    Attention(Box<Attention>),
}

/// Multi-query attention over a feature map.
struct Attention {
    norm: Option<Vec<f32>>,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    /// The depthwise convolutions of stride 2 that halve the keys' and the
    /// values' map, with their norms.
    key_down: Option<(Depthwise, Option<Vec<f32>>)>,
    value_down: Option<(Depthwise, Option<Vec<f32>>)>,
    scale: Option<Vec<f32>>,
}

/// Gemma 3n's encoder of images.
pub(crate) struct MobileNet {
    common: Common,
    stem: Conv,
    stem_bias: Option<Vec<f32>>,
    stem_norm: Option<Vec<f32>>,
    blocks: Vec<Block>,
    /// The blocks that begin a stage, at half the size.
    starts: Vec<bool>,
    /// The blocks whose outputs are joined.
    fused: Vec<bool>,
    fuse_expand: Option<(Linear, Option<Vec<f32>>)>,
    fuse_project: Option<(Linear, Option<Vec<f32>>)>,
    fuse_norm: Option<Vec<f32>>,
    soft_norm: Vec<f32>,
    projection: Linear,
}

impl MobileNet {
    pub fn bind(projector: &Projector) -> Result<MobileNet> {
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let has = |name: &str| file.tensor(name).is_some();
        let dims = |name: &str| file.tensor(name).map(|tensor| tensor.dims.clone());
        let vector = |name: &str| -> Result<Option<Vec<f32>>> {
            match file.tensor(name) {
                Some(tensor) => Ok(Some(projector.vector(name, tensor.n_elements())?)),
                None => Ok(None),
            }
        };
        // A convolution's kernel `[size, size, inputs, outputs]` as a matrix.
        let conv = |name: &str| -> Result<Conv> {
            let shape =
                dims(name).ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
            let [size, _, inputs, outputs] = shape[..] else {
                return Err(Error::format(format!("{name} is not a convolution")));
            };
            Ok(Conv {
                kernels: vit::matrix_of(projector, name, outputs)?,
                size,
                inputs,
            })
        };
        let pointwise = |name: &str| -> Result<Linear> { Ok(conv(name)?.kernels) };
        let depthwise = |name: &str| -> Result<Depthwise> {
            let shape =
                dims(name).ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
            let (size, channels) = (shape[0], shape.iter().skip(2).product());
            let name = name.trim_end_matches(".weight");
            Depthwise::bind(projector, name, channels, (size, size))
        };
        let normed =
            |conv_name: &str, norm_name: &str| -> Result<Option<(Linear, Option<Vec<f32>>)>> {
                match has(conv_name) {
                    true => Ok(Some((pointwise(conv_name)?, vector(norm_name)?))),
                    false => Ok(None),
                }
            };
        let normed_dw =
            |conv_name: &str, norm_name: &str| -> Result<Option<(Depthwise, Option<Vec<f32>>)>> {
                match has(conv_name) {
                    true => Ok(Some((depthwise(conv_name)?, vector(norm_name)?))),
                    false => Ok(None),
                }
            };
        let mut blocks = Vec::new();
        let mut ends = Vec::new();
        for stage in 0..4 {
            let mut found = 0;
            loop {
                let name = |part: &str| format!("v.blk.{stage}.{found}.{part}");
                let block = if has(&name("conv_exp.weight")) {
                    Block::Edge {
                        expand: conv(&name("conv_exp.weight"))?,
                        first: vector(&name("bn1.weight"))?,
                        project: pointwise(&name("conv_pwl.weight"))?,
                        second: vector(&name("bn2.weight"))?,
                    }
                } else if has(&name("attn.query.proj.weight")) {
                    Block::Attention(Box::new(Attention {
                        norm: vector(&name("norm.weight"))?,
                        query: pointwise(&name("attn.query.proj.weight"))?,
                        key: pointwise(&name("attn.key.proj.weight"))?,
                        value: pointwise(&name("attn.value.proj.weight"))?,
                        output: pointwise(&name("attn.output.proj.weight"))?,
                        key_down: normed_dw(
                            &name("attn.key.down_conv.weight"),
                            &name("attn.key.norm.weight"),
                        )?,
                        value_down: normed_dw(
                            &name("attn.value.down_conv.weight"),
                            &name("attn.value.norm.weight"),
                        )?,
                        scale: vector(&name("layer_scale.gamma"))?,
                    }))
                } else if has(&name("dw_start.conv.weight")) || has(&name("pw_exp.conv.weight")) {
                    Block::Inverted {
                        start: normed_dw(
                            &name("dw_start.conv.weight"),
                            &name("dw_start.bn.weight"),
                        )?,
                        expand: normed(&name("pw_exp.conv.weight"), &name("pw_exp.bn.weight"))?,
                        middle: normed_dw(&name("dw_mid.conv.weight"), &name("dw_mid.bn.weight"))?,
                        project: normed(&name("pw_proj.conv.weight"), &name("pw_proj.bn.weight"))?,
                        scale: vector(&name("layer_scale.gamma"))?,
                    }
                } else {
                    break;
                };
                blocks.push(block);
                found += 1;
            }
            if found > 0 {
                ends.push(blocks.len() - 1);
            }
        }
        if blocks.is_empty() {
            return Err(Error::format("the encoder has no blocks"));
        }
        let starts = (0..blocks.len())
            .map(|i| i == 0 || ends.iter().any(|&end| i == end + 1))
            .collect();
        let fused = (0..blocks.len())
            .map(|i| match ends.len() >= 4 {
                true => i == ends[2] || i == ends[3],
                false => i == blocks.len() - 1,
            })
            .collect();
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let width = settings.width;
        let output = file
            .tensor("mm.input_projection.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.input_projection.weight"))?;
        Ok(MobileNet {
            common,
            stem: conv("v.conv_stem.conv.weight")?,
            stem_bias: vector("v.conv_stem.conv.bias")?,
            stem_norm: vector("v.conv_stem.bn.weight")?,
            blocks,
            starts,
            fused,
            fuse_expand: normed(
                "v.msfa.ffn.pw_exp.conv.weight",
                "v.msfa.ffn.pw_exp.bn.weight",
            )?,
            fuse_project: normed(
                "v.msfa.ffn.pw_proj.conv.weight",
                "v.msfa.ffn.pw_proj.bn.weight",
            )?,
            fuse_norm: vector("v.msfa.norm.weight")?,
            soft_norm: projector.vector("mm.soft_emb_norm.weight", width)?,
            projection: projector.linear("mm.input_projection", output, width)?,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The 256 rows of an image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let size = self.common.image_size;
        let square = resize::fit_and_pad(image, size, size, Filter::Bilinear, [0, 0, 0]);
        let planes = resize::normalize(&square, self.common.mean, self.common.std);
        // Places, channels next to each other.
        let mut data = vec![0.0f32; size * size * 3];
        for (channel, plane) in planes.chunks(size * size).enumerate() {
            for (place, &value) in plane.iter().enumerate() {
                data[place * 3 + channel] = value;
            }
        }
        let mut x = Features {
            width: size,
            height: size,
            channels: 3,
            data,
        };
        x = convolve(projector, &x, &self.stem, 2);
        if let Some(bias) = &self.stem_bias {
            for place in x.data.chunks_mut(x.channels) {
                vit::add(place, bias);
            }
        }
        norm(projector, &mut x, self.stem_norm.as_deref());
        gelu(projector, &mut x);
        let mut joined: Vec<Features> = Vec::new();
        for (index, block) in self.blocks.iter().enumerate() {
            let stride = if self.starts[index] { 2 } else { 1 };
            x = match block {
                Block::Edge {
                    expand,
                    first,
                    project,
                    second,
                } => {
                    let mut y = convolve(projector, &x, expand, stride);
                    norm(projector, &mut y, first.as_deref());
                    gelu(projector, &mut y);
                    let mut y = pointwise(projector, &y, project);
                    norm(projector, &mut y, second.as_deref());
                    residual(projector, y, &x)
                }
                Block::Inverted {
                    start,
                    expand,
                    middle,
                    project,
                    scale,
                } => {
                    let mut y = match start {
                        Some((dw, bn)) => {
                            let mut y = depthwise(projector, &x, dw, 1);
                            norm(projector, &mut y, bn.as_deref());
                            y
                        }
                        None => copy(&x),
                    };
                    if let Some((map, bn)) = expand {
                        y = pointwise(projector, &y, map);
                        norm(projector, &mut y, bn.as_deref());
                        gelu(projector, &mut y);
                    }
                    if let Some((dw, bn)) = middle {
                        y = depthwise(projector, &y, dw, stride);
                        norm(projector, &mut y, bn.as_deref());
                        gelu(projector, &mut y);
                    }
                    if let Some((map, bn)) = project {
                        y = pointwise(projector, &y, map);
                        norm(projector, &mut y, bn.as_deref());
                    }
                    if let Some(scale) = scale {
                        vit::scale_rows(projector, &mut y.data, scale);
                    }
                    residual(projector, y, &x)
                }
                Block::Attention(attention) => attend(projector, &x, attention),
            };
            if self.fused[index] {
                joined.push(copy(&x));
            }
        }
        let x = self.fuse(projector, joined)?;
        // Places in order, line by line: the rows.
        let c = x.channels;
        let mut rows = x.data;
        let scale = (c as f32).sqrt();
        rows.iter_mut().for_each(|value| *value *= scale);
        vit::rms_norm_rows(projector, &mut rows, c, Some(&self.soft_norm), EPS);
        let n = rows.len() / c;
        let mut out = vec![0.0f32; n * self.projection.rows];
        vit::multiply(projector, &rows, c, &mut [(&self.projection, &mut out)]);
        vit::rms_norm_rows(projector, &mut out, self.projection.rows, None, EPS);
        let layout = Layout::Grid {
            width: x.width,
            height: x.height,
        };
        let media = Media::new(
            out,
            self.projection.rows,
            layout,
            media_id(projector, image),
        )?;
        Ok(Arc::new(media))
    }

    /// The multi-scale fusion: the joined maps at the size of the first,
    /// the smaller repeated, their channels side by side, a network of 1 by
    /// 1, averages down to 16 by 16, and a norm.
    fn fuse(&self, projector: &Projector, joined: Vec<Features>) -> Result<Features> {
        let first = joined
            .first()
            .ok_or_else(|| Error::format("nothing to fuse"))?;
        let (width, height) = (first.width, first.height);
        let channels: usize = joined.iter().map(|map| map.channels).sum();
        let mut data = vec![0.0f32; width * height * channels];
        let mut offset = 0;
        for map in &joined {
            if width % map.width != 0 || height % map.height != 0 {
                return Err(Error::format("the fused maps are not whole multiples"));
            }
            let (sx, sy) = (width / map.width, height / map.height);
            for y in 0..height {
                for x in 0..width {
                    let from = ((y / sy) * map.width + x / sx) * map.channels;
                    let to = (y * width + x) * channels + offset;
                    data[to..to + map.channels]
                        .copy_from_slice(&map.data[from..from + map.channels]);
                }
            }
            offset += map.channels;
        }
        let mut x = Features {
            width,
            height,
            channels,
            data,
        };
        if let Some((map, bn)) = &self.fuse_expand {
            x = pointwise(projector, &x, map);
            norm(projector, &mut x, bn.as_deref());
            gelu(projector, &mut x);
        }
        if let Some((map, bn)) = &self.fuse_project {
            x = pointwise(projector, &x, map);
            norm(projector, &mut x, bn.as_deref());
        }
        if x.width > OUTPUT_SIDE {
            if x.width % OUTPUT_SIDE != 0 {
                return Err(Error::format("the fused map does not pool to 16"));
            }
            let s = x.width / OUTPUT_SIDE;
            let (ow, oh) = (x.width / s, x.height / s);
            let c = x.channels;
            let mut pooled = vec![0.0f32; ow * oh * c];
            for (index, out) in pooled.chunks_mut(c).enumerate() {
                let (px, py) = (index % ow, index / ow);
                for ky in 0..s {
                    for kx in 0..s {
                        let at = ((py * s + ky) * x.width + px * s + kx) * c;
                        vit::add(out, &x.data[at..at + c]);
                    }
                }
                let count = (s * s) as f32;
                out.iter_mut().for_each(|value| *value /= count);
            }
            x = Features {
                width: ow,
                height: oh,
                channels: c,
                data: pooled,
            };
        }
        norm(projector, &mut x, self.fuse_norm.as_deref());
        Ok(x)
    }
}

/// A copy of a feature map.
fn copy(x: &Features) -> Features {
    Features {
        width: x.width,
        height: x.height,
        channels: x.channels,
        data: x.data.clone(),
    }
}

/// `y` plus `x` where their shapes match, as the blocks add their input.
fn residual(projector: &Projector, mut y: Features, x: &Features) -> Features {
    if (y.width, y.height, y.channels) == (x.width, x.height, x.channels) {
        vit::add_all(projector, &mut y.data, &x.data);
    }
    y
}

/// The RMS norm over the channels of each place, times `gains` where there
/// are some.
fn norm(projector: &Projector, x: &mut Features, gains: Option<&[f32]>) {
    vit::rms_norm_rows(projector, &mut x.data, x.channels, gains, EPS);
}

/// GELU of every value, as ggml's `gelu`.
fn gelu(projector: &Projector, x: &mut Features) {
    vit::activate(projector, Activation::Gelu, &mut x.data);
}

/// The walk of a kernel over a feature map: with a stride of one the zeros
/// around it are even, and with more they are TensorFlow's "same", the odd
/// one after.
fn walk(x: &Features, (across, down): (usize, usize), stride: usize) -> Walk {
    let side = |input: usize, size: usize| match stride {
        1 => (size / 2, input),
        _ => {
            let out = input.div_ceil(stride);
            let total = ((out - 1) * stride + size).saturating_sub(input);
            (total / 2, out)
        }
    };
    let (left, width) = side(x.width, across);
    let (top, height) = side(x.height, down);
    Walk {
        stride,
        before: (left, top),
        out: (width, height),
    }
}

/// A convolution of 1 by 1: the map of each place.
fn pointwise(projector: &Projector, x: &Features, map: &Linear) -> Features {
    let places = x.width * x.height;
    let mut data = vec![0.0f32; places * map.rows];
    vit::multiply(projector, &x.data, x.channels, &mut [(map, &mut data)]);
    Features {
        width: x.width,
        height: x.height,
        channels: map.rows,
        data,
    }
}

/// A convolution over every channel.
fn convolve(projector: &Projector, x: &Features, conv: &Conv, stride: usize) -> Features {
    let walk = walk(x, (conv.size, conv.size), stride);
    Features {
        width: walk.out.0,
        height: walk.out.1,
        channels: conv.kernels.rows,
        data: conv.apply(projector, &x.data, 1, (x.width, x.height), walk),
    }
}

/// A depthwise convolution: each channel with its own kernel.
fn depthwise(projector: &Projector, x: &Features, kernel: &Depthwise, stride: usize) -> Features {
    let walk = walk(x, (kernel.across(), kernel.across()), stride);
    Features {
        width: walk.out.0,
        height: walk.out.1,
        channels: x.channels,
        data: kernel.apply(projector, &x.data, (x.width, x.height), walk),
    }
}

/// Multi-query attention: every place's heads of queries to one head of
/// keys and values, of the map or of half of it.
fn attend(projector: &Projector, x: &Features, att: &Attention) -> Features {
    let mut normed = copy(x);
    if let Some(gains) = &att.norm {
        norm(projector, &mut normed, Some(gains));
    }
    let q = pointwise(projector, &normed, &att.query);
    let reduced = |down: &Option<(Depthwise, Option<Vec<f32>>)>| match down {
        Some((dw, bn)) => {
            let mut y = depthwise(projector, &normed, dw, 2);
            norm(projector, &mut y, bn.as_deref());
            y
        }
        None => copy(&normed),
    };
    let k = pointwise(projector, &reduced(&att.key_down), &att.key);
    let v = pointwise(projector, &reduced(&att.value_down), &att.value);
    let d = k.channels;
    let heads = q.channels / d;
    let n = x.width * x.height;
    let m = k.width * k.height;
    let scale = 1.0 / (d as f32).sqrt();
    let mut attended = vec![0.0f32; n * heads * d];
    let sight = Sight {
        queries: 0..n,
        keys: 0..m,
    };
    vit::attend_sights(
        projector,
        &q.data,
        &k.data,
        &v.data,
        Heads::of(heads * d, d, heads),
        &[sight],
        scale,
        None,
        &mut attended,
    );
    let attended = Features {
        width: x.width,
        height: x.height,
        channels: heads * d,
        data: attended,
    };
    let mut y = pointwise(projector, &attended, &att.output);
    if y.channels == x.channels {
        if let Some(scale) = &att.scale {
            vit::scale_rows(projector, &mut y.data, scale);
        }
        vit::add_all(projector, &mut y.data, &x.data);
    }
    y
}
