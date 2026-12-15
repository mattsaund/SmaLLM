//! DeepSeek-V4.1's encoder of images (`deepseek41v`), and DeepSeek-V4's
//! (`deepseek4v`), as DeepSeek's code runs them and llama.cpp's `mtmd`
//! ports them.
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
//!
//! DeepSeek-V4 shares the encoder and the aligner. Its block has at most 384
//! rows, planned again with fewer until they fit, and an image more than 8
//! times as wide as tall is stretched rather than padded. Its lines of
//! squares go in pairs, read a column of both at a time, with a line of the
//! file's pad rows to make the last pair, and two more pad rows before the
//! end where the pairs' rows are odd. Its model also pads the block's start
//! to a whole multiple of 4 places, which depends on where it is placed:
//! the block carries the pad row as its lead (`Media::with_lead`), which a
//! prompt adds. The block sees itself both ways, as DeepSeek's model reads
//! it. DeepSeek's code rounds V4's pixels to bfloat16 as well, which
//! llama.cpp skips for V4.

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
/// `vision_max_n_token`, and DeepSeek-V4's.
const MAX_ROWS: usize = 1024;
const MAX_ROWS_V4: usize = 384;

/// How many times as wide as tall DeepSeek-V4 plans an image at most.
const MAX_RATIO_V4: usize = 8;

/// The multiple of places DeepSeek-V4's block starts at, before its start
/// row, whose pads its planning leaves room for.
const ALIGN_V4: usize = 4;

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
    /// DeepSeek-V4's pad row, which also marks it from V4.1.
    pad: Option<Vec<f32>>,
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
            pad: match settings.projector == "deepseek4v" {
                true => Some(projector.vector("v.token_embd.img_pad", output)?),
                false => None,
            },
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
        let (iw, ih) = (image.width(), image.height());
        let (width, height) = match self.pad {
            Some(_) => plan_v4(iw, ih, patch, self.merge, self.min_pixels),
            None => plan_grid(iw, ih, patch, self.merge, MAX_ROWS, self.min_pixels),
        };
        let padded = match self.pad.is_some() && iw >= MAX_RATIO_V4 * ih {
            true => resize::resize(image, width, height, Filter::Bicubic),
            false => resize::pillow_pad(image, width, height, Filter::Bicubic, PAD),
        };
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
        match &self.pad {
            Some(pad) => {
                // Pairs of lines, a column of both at a time.
                let (lines, row_len) = (squares_down + squares_down % 2, squares_across + 1);
                for at in 0..lines * row_len {
                    let (pair, within) = (at / (2 * row_len), at % (2 * row_len));
                    let (line, column) = (2 * pair + within % 2, within / 2);
                    let row = match (line < squares_down, column < squares_across) {
                        (false, _) => &pad[..],
                        (true, false) => &self.newline[..],
                        (true, true) => {
                            let index = line * squares_across + column;
                            &grid[index * out..(index + 1) * out]
                        }
                    };
                    rows.extend_from_slice(row);
                }
                for _ in 0..(lines / 2 * row_len) % 2 * 2 {
                    rows.extend_from_slice(pad);
                }
            }
            None => {
                for line in grid.chunks(squares_across * out) {
                    rows.extend_from_slice(line);
                    rows.extend_from_slice(&self.newline);
                }
            }
        }
        rows.extend_from_slice(&self.end);
        let media = Media::new(rows, out, Layout::Line, media_id(projector, image))?;
        // V4's block, from its start row to its end row, sees itself both
        // ways, and pad rows before it bring its start to a whole multiple
        // of 4 places. V4.1 reads its block in order.
        Ok(Arc::new(match &self.pad {
            Some(pad) => media.together(true).with_lead(pad.clone(), ALIGN_V4),
            None => media,
        }))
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

/// The rows of DeepSeek-V4's block of an image padded to `height` by `width`
/// pixels, without the pads before it, as its `grid_tokens` counts them.
fn rows_v4(height: usize, width: usize, patch: usize, merge: usize) -> usize {
    let (lines, columns) = (
        (height / patch).div_ceil(merge),
        (width / patch).div_ceil(merge),
    );
    let row_len = columns + 1;
    let paired = lines + lines % 2;
    paired * row_len + 2 + paired / 2 * row_len % 2 * 2
}

/// The size DeepSeek-V4's `load_image` brings an image to, as its
/// `safe_resize` plans it: at most 8 times as wide as tall, grown to
/// `min_pixels` where it has fewer, rounded up to whole patches, and where
/// its block would have more than 384 rows less room for the pads before it,
/// solved for the largest size of its shape that fits, with one row less
/// each time until one does.
fn plan_v4(
    width: usize,
    height: usize,
    patch: usize,
    merge: usize,
    min_pixels: usize,
) -> (usize, usize) {
    let (mut width, mut height) = (width, height);
    if width > height * MAX_RATIO_V4 {
        width = height * MAX_RATIO_V4;
    }
    if min_pixels > 0 && width * height > 0 && width * height < min_pixels {
        let ratio = (min_pixels as f64 / (width as f64 * height as f64)).sqrt();
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    let mut best = (
        width.div_ceil(patch) * patch,
        height.div_ceil(patch) * patch,
    );
    let most = MAX_ROWS_V4 - (ALIGN_V4 - 1);
    let mut budget = most;
    while rows_v4(best.1, best.0, patch, merge) > most && budget > 8 {
        best = solve_v4(width, height, patch, merge, budget);
        budget -= 1;
    }
    best
}

/// DeepSeek-V4's `solve_resize_ratio`: the largest size of the shape of
/// `width` by `height` whose block has about `most` rows, with an even
/// number of lines of squares.
fn solve_v4(
    width: usize,
    height: usize,
    patch: usize,
    merge: usize,
    most: usize,
) -> (usize, usize) {
    let ratio = height as f64 / width as f64;
    let max_w = ((most - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
    let max_h = max_w * ratio;
    let cell = patch * merge;
    if max_w < 1.0 {
        let lines = (most - 2) / 2;
        (cell, (lines - lines % 2) * cell)
    } else if max_h < 2.0 {
        let columns = ((most - 2) / 2).saturating_sub(1).max(2);
        (columns * cell, 2 * cell)
    } else {
        let (max_w, max_h) = (max_w.floor(), max_h.floor() as usize);
        let max_h = (max_h - max_h % 2) as f64;
        let beta = (max_w * cell as f64 / width as f64).min(max_h * cell as f64 / height as f64);
        (
            (width as f64 * beta / patch as f64).floor() as usize * patch,
            (height as f64 * beta / patch as f64).floor() as usize * patch,
        )
    }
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
    fn deepseek_v4_plans_images_as_its_code_does() {
        // Width, height, stretched, and rows without the lead pads, from
        // DeepSeek-V4's image_processor.py run on these sizes.
        let expected = [
            ((640, 488), (644, 490, false, 206)),
            ((1100, 900), (812, 672, false, 338)),
            ((654, 150), (812, 196, false, 130)),
            ((100, 100), (392, 392, false, 114)),
            ((4000, 3000), (882, 658, false, 354)),
            ((3000, 200), (1610, 210, true, 242)),
            ((200, 3000), (168, 2520, false, 302)),
            ((2000, 2000), (756, 756, false, 346)),
            ((50, 900), (98, 1638, false, 162)),
        ];
        for ((w, h), (width, height, stretched, rows)) in expected {
            assert_eq!(plan_v4(w, h, 14, 3, 147_456), (width, height), "{w} by {h}");
            assert_eq!(w >= MAX_RATIO_V4 * h, stretched, "{w} by {h}");
            assert_eq!(rows_v4(height, width, 14, 3), rows, "{w} by {h}");
        }
    }

    #[test]
    fn floats_round_to_bfloat16_ties_to_even() {
        assert_eq!(to_bf16(1.0), 1.0);
        // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: to the even, 1.
        assert_eq!(to_bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(to_bf16(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
    }
}
