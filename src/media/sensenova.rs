//! SenseNova U1's encoder of images (`sensenova_u1`), as its model's code
//! (NEO) runs it.
//!
//! SenseNova U1 reads images in its language model itself, so its encoder
//! is two convolutions. An image is resized as Qwen2.5-VL's processor
//! resizes it, to sides of whole multiples of 32 with 512 by 512 to 2048 by
//! 2048 pixels, as the model's chat code asks of `load_image_native`, and
//! stretched to them with Pillow's bicubic filter. A convolution of 16 by 16
//! makes a row of 1,024 of each patch, which goes through an exact GELU. The
//! first half of the row turns by the patch's column and the second half by
//! its line, pair by pair. A convolution of 2 by 2 makes a row of the language
//! model's width of each square of four patches.
//!
//! The rows take one place of the sequence and see each other both ways.
//! The language model turns the second half of each head by their line and
//! column ([`Layout::Plane`]).
//!
//! llama.cpp takes the tanh form of the GELU, rounds the sides' halves away
//! from zero, takes 16 by 16 squares of 32 pixels at least, and pads an
//! image to its sides rather than stretching it. The model takes the exact
//! GELU, rounds halves to even and stretches the image.

use std::sync::Arc;

use super::convolve::Conv;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, convolve, media_id};
use super::vit;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Media};

/// The fewest and most pixels of a resized image, as the model's chat code
/// loads an image (`load_image_native(min_pixels=512*512,
/// max_pixels=min(2048*2048, ...))`). Its own defaults are lower.
const MIN_PIXELS: usize = 512 * 512;
const MAX_PIXELS: usize = 2048 * 2048;

/// The rotary base of the patches' turns.
const ROPE_BASE: f64 = 10_000.0;

/// SenseNova U1's encoder of images.
pub(crate) struct SenseNova {
    common: Common,
    patches: PatchEmbedding,
    /// The width of a patch's row.
    width: usize,
    /// The convolution of each square of patches.
    merge: Conv,
}

impl SenseNova {
    pub fn bind(projector: &Projector) -> Result<SenseNova> {
        let common = Common::read_unsized(projector)?;
        let width = projector
            .gguf()
            .tensor("v.patch_embd.weight")
            .and_then(|tensor| tensor.dims.last().copied())
            .ok_or_else(|| Error::format("missing tensor: v.patch_embd.weight"))?;
        if width % 4 != 0 {
            return Err(Error::format("the patches' rows do not split in pairs"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let side = projector
            .gguf()
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        let merge = Conv::bind(projector, "mm.0", side)?;
        if merge.inputs != width {
            return Err(Error::format("the merge reads rows of another width"));
        }
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        if merge.kernels.rows != settings.output {
            return Err(Error::format("the merge makes rows of another width"));
        }
        Ok(SenseNova {
            common,
            patches,
            width,
            merge,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.merge.kernels.rows
    }

    /// The rows of an image, line by line.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let p = self.common.patch_size;
        let side = self.merge.size;
        let (width, height) = resize::smart_size(
            image.width(),
            image.height(),
            p * side,
            MIN_PIXELS,
            MAX_PIXELS,
        )?;
        let resized = resize::resize(image, width, height, Filter::Bicubic);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        drop(resized);
        let mut x = self.patches.apply(projector, &planes, width, height);
        drop(planes);
        vit::activate(projector, vit::Activation::GeluErf, &mut x);
        let (across, down) = (width / p, height / p);
        let half = self.width / 2;
        let freqs: Vec<f64> = (0..half / 2)
            .map(|i| ROPE_BASE.powf(-2.0 * i as f64 / half as f64))
            .collect();
        for (index, row) in x.chunks_exact_mut(self.width).enumerate() {
            let (line, column) = (index / across, index % across);
            let (first, second) = row.split_at_mut(half);
            turn(first, column, &freqs);
            turn(second, line, &freqs);
        }
        let (rows, (out_w, out_h)) = convolve(projector, &x, (across, down), &self.merge, side, 0);
        let layout = Layout::Plane {
            width: out_w,
            height: out_h,
        };
        let media = Media::new(rows, self.width(), layout, media_id(projector, image))?;
        Ok(Arc::new(media.together(true)))
    }
}

/// Turns each pair of neighbors of `values` by `position` times its
/// frequency.
fn turn(values: &mut [f32], position: usize, freqs: &[f64]) {
    for (pair, frequency) in values.chunks_exact_mut(2).zip(freqs) {
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * cos - b * sin;
        pair[1] = a * sin + b * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_of_zero_keeps_the_row_and_others_keep_its_length() {
        let freqs = [1.0, 0.01];
        let row = [0.3f32, -0.4, 1.0, 2.0];
        let mut kept = row;
        turn(&mut kept, 0, &freqs);
        assert_eq!(kept, row);
        let mut turned = row;
        turn(&mut turned, 7, &freqs);
        for (before, after) in row.chunks(2).zip(turned.chunks(2)) {
            let length = |pair: &[f32]| pair[0].hypot(pair[1]);
            assert!((length(before) - length(after)).abs() < 1e-6);
        }
        // The first pair turns by 7 radians.
        let (sin, cos) = 7.0f32.sin_cos();
        assert!((turned[0] - (0.3 * cos + 0.4 * sin)).abs() < 1e-6);
    }
}
