//! Reka Edge's encoder of images (`yasa2`), a ConvNeXt V2, as Reka's code
//! runs it and llama.cpp's `mtmd` ports it.
//!
//! An image is read as Reka's processor reads it. A large one is cut into
//! at most 4 tiles, as MiniCPM-V's processor cuts its slices (LLaVA-UHD), and
//! read whole as well. A small one is read whole. Each piece is stretched to
//! 512 pixels square with Pillow's bicubic filter.
//!
//! A convolution of 4 by 4 with a step of 4 and a layer norm over the
//! channels make a grid of 128 by 128. Four stages follow, each but the
//! first after a layer norm and a convolution of 2 by 2 that halves the grid,
//! of 3, 3, 27 and 3 blocks. A block is a depthwise convolution of 7 by 7, a
//! layer norm, a map to four times the channels, an exact GELU, global
//! response normalization (GRN) and a map back, added to its input. The 16
//! by 16 places of 2,816 channels left get the file's positions, each square
//! of 2 by 2 is averaged, and an exact GELU network makes each of the 64 rows
//! the language model's. The pieces' rows go one after another between
//! `<image>` and `</image>`, the tiles line by line and the whole image
//! last.
//!
//! The layer norms' epsilon is the model's, 10^-6, where llama.cpp takes the
//! file's 10^-12, and llama.cpp reads every image as one stretched piece.

use std::sync::Arc;

use super::minicpmv::{best_resize, refine_size, sliced_grid};
use super::resize::{self, Filter};
use super::vision::{Common, Conv, PatchEmbedding, convolve, media_id};
use super::vit;
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The side every piece is stretched to.
const SIDE: usize = 512;

/// The most tiles of an image, and the multiple their sides are rounded to.
const MOST_TILES: usize = 4;
const ALIGN: usize = 14;

/// The epsilon of the layer norms.
const EPS: f32 = 1e-6;

/// The side of the pooled grid.
const POOLED: usize = 8;

/// A ConvNeXt V2 block.
struct Block {
    /// The depthwise convolution's taps, each tap's weights for every
    /// channel together.
    taps: Vec<f32>,
    bias: Vec<f32>,
    norm: Norm,
    up: Linear,
    grn_gain: Vec<f32>,
    grn_bias: Vec<f32>,
    down: Linear,
}

/// A stage: the layer norm and convolution that halve the grid, where it
/// has them, and its blocks.
struct Stage {
    down: Option<(Norm, Conv)>,
    blocks: Vec<Block>,
}

/// Reka Edge's encoder of images.
pub(crate) struct Yasa {
    common: Common,
    patches: PatchEmbedding,
    patch_norm: Norm,
    stages: Vec<Stage>,
    positions: Vec<f32>,
    up: Linear,
    down: Linear,
}

impl Yasa {
    pub fn bind(projector: &Projector) -> Result<Yasa> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        // The patch convolution's channels: the last of its four sides.
        let first = file
            .tensor("v.patch_embd.weight")
            .and_then(|tensor| tensor.dims.last().copied())
            .ok_or_else(|| Error::format("missing tensor: v.patch_embd.weight"))?;
        let patches = PatchEmbedding::bind(projector, first, common.patch_size)?;
        let patch_norm = projector.norm("v.patch_ln", first)?;
        let mut stages = Vec::new();
        let mut channels = first;
        for index in 0.. {
            let name = |part: &str| format!("v.stage.{index}.{part}");
            let down = match file.tensor(&name("down.conv.weight")) {
                Some(_) => {
                    let norm = projector.norm(&name("down.ln"), channels)?;
                    let conv = Conv::bind(projector, &name("down.conv"), 2)?;
                    if conv.inputs != channels {
                        return Err(Error::format("a stage's convolution does not chain"));
                    }
                    channels = conv.kernels.rows;
                    Some((norm, conv))
                }
                None => None,
            };
            let mut blocks = Vec::new();
            for block in 0.. {
                let name = |part: &str| format!("v.stage.{index}.blk.{block}.{part}");
                if file.tensor(&name("dw.weight")).is_none() {
                    break;
                }
                let weights = projector.vector(&name("dw.weight"), 49 * channels)?;
                // From a channel's 49 taps after another's to each tap's
                // channels together.
                let mut taps = vec![0.0f32; 49 * channels];
                for (channel, own) in weights.chunks(49).enumerate() {
                    for (tap, &weight) in own.iter().enumerate() {
                        taps[tap * channels + channel] = weight;
                    }
                }
                let hidden = rows(&name("pw1.weight"))?;
                blocks.push(Block {
                    taps,
                    bias: projector.vector(&name("dw.bias"), channels)?,
                    norm: projector.norm(&name("ln"), channels)?,
                    up: projector.linear(&name("pw1"), hidden, channels)?,
                    grn_gain: projector.vector(&name("grn.weight"), hidden)?,
                    grn_bias: projector.vector(&name("grn.bias"), hidden)?,
                    down: projector.linear(&name("pw2"), channels, hidden)?,
                });
            }
            if down.is_none() && blocks.is_empty() {
                break;
            }
            stages.push(Stage { down, blocks });
        }
        if stages.is_empty() {
            return Err(Error::format("the encoder has no stages"));
        }
        let places = file
            .tensor("v.vision_pos_embed")
            .map(|tensor| tensor.n_elements() / channels.max(1))
            .ok_or_else(|| Error::format("missing tensor: v.vision_pos_embed"))?;
        let hidden = rows("mm.0.weight")?;
        Ok(Yasa {
            positions: projector.vector("v.vision_pos_embed", places * channels)?,
            up: projector.linear("mm.0", hidden, channels)?,
            down: projector.linear("mm.2", settings.output, hidden)?,
            common,
            patches,
            patch_norm,
            stages,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image: 64 for each piece, the tiles first.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let (width, height) = (image.width(), image.height());
        let grid = sliced_grid(width, height, SIDE, MOST_TILES);
        let (whole_w, whole_h) =
            best_resize(width as f64, height as f64, SIDE, ALIGN, grid.is_none());
        let whole = resize::resize(image, whole_w, whole_h, Filter::Bicubic);
        let mut pieces = Vec::new();
        if let Some((across, down)) = grid {
            let (refined_w, refined_h) = refine_size(width, height, (across, down), SIDE, ALIGN);
            let refined = resize::resize(image, refined_w, refined_h, Filter::Bicubic);
            let (tile_w, tile_h) = (refined_w / across, refined_h / down);
            for y in 0..down {
                for x in 0..across {
                    pieces.push(resize::crop(
                        &refined,
                        x * tile_w,
                        y * tile_h,
                        tile_w,
                        tile_h,
                    ));
                }
            }
        }
        pieces.push(whole);
        let mut rows = Vec::with_capacity(pieces.len() * POOLED * POOLED * self.width());
        for piece in &pieces {
            let square = resize::resize(piece, SIDE, SIDE, Filter::Bicubic);
            rows.extend(self.piece(projector, &square)?);
        }
        Ok(Arc::new(Media::new(
            rows,
            self.width(),
            Layout::Line,
            media_id(projector, image),
        )?))
    }

    /// The 64 rows of a piece of 512 pixels square.
    fn piece(&self, projector: &Projector, image: &Image) -> Result<Vec<f32>> {
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let p = self.common.patch_size;
        let mut x = self.patches.apply(projector, &planes, SIDE, SIDE);
        drop(planes);
        let (mut across, mut down) = (SIDE / p, SIDE / p);
        let mut channels = self.patch_norm.gain.len();
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.patch_norm, EPS, &mut normed);
        x = normed;
        for stage in &self.stages {
            if let Some((norm, conv)) = &stage.down {
                let mut normed = vec![0.0f32; x.len()];
                vit::layer_norm_rows(projector, &x, norm, EPS, &mut normed);
                let (y, sides) = convolve(projector, &normed, (across, down), conv, 2, 0);
                (x, (across, down)) = (y, sides);
                channels = conv.kernels.rows;
            }
            for block in &stage.blocks {
                self.block(projector, block, &mut x, (across, down), channels);
            }
        }
        // The file's positions, then each square of the grid averaged.
        if self.positions.len() != x.len() {
            return Err(Error::invalid("the grid is not the positions' size"));
        }
        vit::add(&mut x, &self.positions);
        let (step_x, step_y) = ((across / POOLED).max(1), (down / POOLED).max(1));
        let (out_x, out_y) = (across / step_x, down / step_y);
        let mut pooled = vec![0.0f32; out_x * out_y * channels];
        let count = (step_x * step_y) as f32;
        for (index, out) in pooled.chunks_mut(channels).enumerate() {
            let (ox, oy) = (index % out_x, index / out_x);
            for dy in 0..step_y {
                for dx in 0..step_x {
                    let at = ((oy * step_y + dy) * across + ox * step_x + dx) * channels;
                    vit::add(out, &x[at..at + channels]);
                }
            }
            out.iter_mut().for_each(|value| *value /= count);
        }
        drop(x);
        let rows = out_x * out_y;
        let hidden = self.up.rows;
        let mut middle = vec![0.0f32; rows * hidden];
        vit::multiply(projector, &pooled, channels, &mut [(&self.up, &mut middle)]);
        middle
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut out = vec![0.0f32; rows * self.width()];
        vit::multiply(projector, &middle, hidden, &mut [(&self.down, &mut out)]);
        Ok(out)
    }

    /// A block over the grid `x` of `across` by `down` places of `channels`
    /// each, line by line.
    fn block(
        &self,
        projector: &Projector,
        block: &Block,
        x: &mut [f32],
        (across, down): (usize, usize),
        channels: usize,
    ) {
        // The depthwise convolution of 7 by 7, zeros past the edges.
        let mut h = vec![0.0f32; x.len()];
        for y in 0..down {
            for column in 0..across {
                let out = &mut h[(y * across + column) * channels..][..channels];
                out.copy_from_slice(&block.bias);
                for ky in 0..7 {
                    let Some(sy) = (y + ky).checked_sub(3).filter(|&sy| sy < down) else {
                        continue;
                    };
                    for kx in 0..7 {
                        let Some(sx) = (column + kx).checked_sub(3).filter(|&sx| sx < across)
                        else {
                            continue;
                        };
                        let input = &x[(sy * across + sx) * channels..][..channels];
                        let taps = &block.taps[(ky * 7 + kx) * channels..][..channels];
                        for ((out, &value), &tap) in out.iter_mut().zip(input).zip(taps) {
                            *out += tap * value;
                        }
                    }
                }
            }
        }
        let mut normed = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, &h, &block.norm, EPS, &mut normed);
        drop(h);
        let places = across * down;
        let hidden = block.up.rows;
        let mut middle = vec![0.0f32; places * hidden];
        vit::multiply(
            projector,
            &normed,
            channels,
            &mut [(&block.up, &mut middle)],
        );
        drop(normed);
        middle
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        // Global response normalization: each channel's norm over the grid,
        // over the mean of the channels' norms.
        let mut norms = vec![0.0f64; hidden];
        for row in middle.chunks(hidden) {
            for (sum, &value) in norms.iter_mut().zip(row) {
                *sum += f64::from(value) * f64::from(value);
            }
        }
        norms.iter_mut().for_each(|sum| *sum = sum.sqrt());
        let mean = norms.iter().sum::<f64>() / hidden as f64;
        let scale: Vec<f32> = norms.iter().map(|&n| (n / (mean + 1e-6)) as f32).collect();
        for row in middle.chunks_mut(hidden) {
            for (((value, &scale), &gain), &bias) in row
                .iter_mut()
                .zip(&scale)
                .zip(&block.grn_gain)
                .zip(&block.grn_bias)
            {
                *value += gain * (*value * scale) + bias;
            }
        }
        let mut out = vec![0.0f32; places * channels];
        vit::multiply(projector, &middle, hidden, &mut [(&block.down, &mut out)]);
        vit::add(x, &out);
    }
}
