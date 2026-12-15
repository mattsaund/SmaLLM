//! DeepSeek-V4.1's encoder of images (`deepseek41v`), as DeepSeek's code
//! runs it and llama.cpp's `mtmd` ports it.
//!
//! The image is fitted and padded with gray (127) as Pillow's `ImageOps.pad`
//! does it, with Pillow's bicubic filter, to whole patches of 14 pixels: at
//! least the file's fewest pixels, and few enough that its block of rows,
//! below, has at most 1,024. Its normalized pixels are rounded to bfloat16,
//! as DeepSeek's `load_image` rounds them. A ViT at the image's own size
//! follows, with RMS norms, gated SiLU networks and Qwen's 2D rope, no class
//! row and no learned positions. Then the aligner: the patches in squares of
//! 3 by 3, the grid padded with zeros to whole squares, each channel's nine
//! values together as `F.unfold` lays them out, through an exact GELU
//! network. What the language model reads is a block in reading order: the
//! file's start row, then each line of squares and the file's newline row,
//! then its end row.

use std::sync::Arc;

use super::qwen::rope_angles;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The most rows of the block of an image, DeepSeek-V4.1's
/// `vision_max_n_token`.
const MAX_ROWS: usize = 1024;

/// The gray the image is padded with.
const PAD: [u8; 3] = [127, 127, 127];

/// DeepSeek-V4.1's encoder of images.
pub(crate) struct DeepseekV4 {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    up: Linear,
    down: Linear,
    /// The rows that start and end the block, and end each line of it.
    start: Vec<f32>,
    end: Vec<f32>,
    newline: Vec<f32>,
    /// Patches merged into a row, per side.
    merge: usize,
    min_pixels: usize,
}

impl DeepseekV4 {
    pub fn bind(projector: &Projector) -> Result<DeepseekV4> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let width = settings.width;
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::Silu,
        )?;
        vit.rms = true;
        if vit.head_dim % 4 != 0 {
            return Err(Error::format("the encoder's heads do not split into four"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let file = projector.gguf();
        let merge = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(3);
        if !(1..=8).contains(&merge) {
            return Err(Error::format("the merging of patches is out of range"));
        }
        let hidden = file
            .tensor("mm.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.1.weight"))?;
        let output = settings.output;
        Ok(DeepseekV4 {
            common,
            vit,
            patches,
            up: projector.linear("mm.1", hidden, width * merge * merge)?,
            down: projector.linear("mm.2", output, hidden)?,
            start: projector.vector("v.token_embd.img_start", output)?,
            end: projector.vector("v.token_embd.img_end", output)?,
            newline: projector.vector("v.image_newline", output)?,
            merge,
            min_pixels: file.get_usize("clip.vision.image_min_pixels").unwrap_or(0),
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The block of an image: its start row, each line of squares with a
    /// newline row after it, and its end row.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let (width, height) = plan_grid(
            image.width(),
            image.height(),
            patch,
            self.merge,
            MAX_ROWS,
            self.min_pixels,
        );
        let padded = resize::pillow_pad(image, width, height, Filter::Bicubic, PAD);
        let mut planes = resize::normalize(&padded, self.common.mean, self.common.std);
        planes.iter_mut().for_each(|value| *value = to_bf16(*value));
        let (across, down) = (width / patch, height / patch);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let places: Vec<(usize, usize)> = (0..across * down)
            .map(|index| (index % across, index / across))
            .collect();
        let rope = rope_angles(&places, self.vit.head_dim);
        let pass = Pass {
            rope: Some(&rope),
            rope_parts: 1,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        // The aligner: squares of the grid padded with zeros, each channel's
        // values of a square together, a line of the square at a time.
        let (d, m) = (self.vit.width, self.merge);
        let (squares_across, squares_down) = (across.div_ceil(m), down.div_ceil(m));
        let count = squares_across * squares_down;
        let cols = d * m * m;
        let mut squares = vec![0.0f32; count * cols];
        for (index, out) in squares.chunks_mut(cols).enumerate() {
            let (sx, sy) = (index % squares_across, index / squares_across);
            for dy in 0..m {
                for dx in 0..m {
                    let (px, py) = (sx * m + dx, sy * m + dy);
                    if px >= across || py >= down {
                        continue;
                    }
                    let row = &x[(py * across + px) * d..(py * across + px + 1) * d];
                    for (channel, &value) in row.iter().enumerate() {
                        out[channel * m * m + dy * m + dx] = value;
                    }
                }
            }
        }
        drop(x);
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &squares, cols, &mut [(&self.up, &mut hidden)]);
        drop(squares);
        hidden
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut grid = vec![0.0f32; count * self.down.rows];
        let hidden_width = self.up.rows;
        vit::multiply(
            projector,
            &hidden,
            hidden_width,
            &mut [(&self.down, &mut grid)],
        );
        let out = self.width();
        let mut rows = Vec::with_capacity((squares_down * (squares_across + 1) + 2) * out);
        rows.extend_from_slice(&self.start);
        for line in grid.chunks(squares_across * out) {
            rows.extend_from_slice(line);
            rows.extend_from_slice(&self.newline);
        }
        rows.extend_from_slice(&self.end);
        Ok(Arc::new(Media::new(
            rows,
            out,
            Layout::Line,
            media_id(projector, image),
        )?))
    }
}

/// The size DeepSeek-V4.1's `load_image` pads an image to, as llama.cpp's
/// `plan_grid` ports it: grown to `min_pixels` where it has fewer, rounded up
/// to whole patches, and where its block of rows would be more than
/// `most`, the largest size of its shape whose block fits.
fn plan_grid(
    width: usize,
    height: usize,
    patch: usize,
    merge: usize,
    most: usize,
    min_pixels: usize,
) -> (usize, usize) {
    let rows = |h: usize, w: usize| {
        let (lines, columns) = ((h / patch).div_ceil(merge), (w / patch).div_ceil(merge));
        lines * (columns + 1) + 2
    };
    let (mut width, mut height) = (width, height);
    if min_pixels > 0 && width * height > 0 && width * height < min_pixels {
        let ratio = (min_pixels as f64 / (width as f64 * height as f64)).sqrt();
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    let (mut best_width, mut best_height) = (
        width.div_ceil(patch) * patch,
        height.div_ceil(patch) * patch,
    );
    if rows(best_height, best_width) > most {
        let ratio = height as f64 / width as f64;
        let max_w = ((most - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
        let max_h = max_w * ratio;
        let cell = patch * merge;
        if max_w < 1.0 {
            (best_width, best_height) = (cell, (most - 2) / 2 * cell);
        } else if max_h < 1.0 {
            (best_width, best_height) = ((most - 3) * cell, cell);
        } else {
            let beta = (max_w.floor() * cell as f64 / width as f64)
                .min(max_h.floor() * cell as f64 / height as f64);
            best_height = (height as f64 * beta / patch as f64).floor() as usize * patch;
            best_width = (width as f64 * beta / patch as f64).floor() as usize * patch;
        }
    }
    (best_width, best_height)
}

/// `value` rounded to bfloat16, to nearest and ties to even, as a float.
fn to_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_images_grow_and_large_ones_fit_the_block() {
        // At least 544 by 544 pixels: a photo of 640 by 488 has more.
        assert_eq!(plan_grid(640, 488, 14, 3, 1024, 295_936), (644, 490));
        // A small image grows to the fewest pixels, in whole patches.
        let (w, h) = plan_grid(100, 100, 14, 3, 1024, 295_936);
        assert!(w * h >= 295_936 && w % 14 == 0 && h % 14 == 0);
        // A large one fits its block in 1,024 rows.
        let (w, h) = plan_grid(4000, 3000, 14, 3, 1024, 295_936);
        let rows = (h / 14).div_ceil(3) * ((w / 14).div_ceil(3) + 1) + 2;
        assert!(rows <= 1024, "{w} by {h}: {rows}");
    }

    #[test]
    fn floats_round_to_bfloat16_ties_to_even() {
        assert_eq!(to_bf16(1.0), 1.0);
        // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: to the even, 1.
        assert_eq!(to_bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(to_bf16(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
    }
}
