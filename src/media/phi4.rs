//! Phi-4-reasoning-vision's encoder of images (`phi4`): SigLIP 2 at the
//! image's own size (NaFlex), as Microsoft's code runs it.
//!
//! The image keeps its size where it has between 256 and 3,600 patches of
//! 16 pixels: it is only made whole patches, as few as it had or fewer.
//! Outside that it is scaled to the nearer limit. The size comes from a
//! binary search over the scale, as SigLIP 2's processor finds it, and the
//! image is resized with Pillow's bilinear filter, as transformers 4.56
//! does. The learned positions of a square of 16 by 16 patches are resized
//! to the image's grid. Phi-4 reads the second to last block, so the file
//! has one block fewer than SigLIP 2 and no norm after them. No patches are
//! merged: each goes through a GELU network to the language model's width,
//! between no marks of its own.
//!
//! llama.cpp departs from Microsoft's code in two places, and this follows
//! Microsoft's: llama.cpp sizes the image as Qwen's processor does, and its
//! projector's GELU is the tanh form where Microsoft's is exact.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row, resize_positions};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The fewest and most patches of an image, as Microsoft's processor sets
/// them, for files that do not say.
const MIN_PATCHES: usize = 256;
const MAX_PATCHES: usize = 3600;

/// Phi-4-reasoning-vision's encoder.
pub(crate) struct Phi4 {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned positions of a square of `side` by `side` patches, a row
    /// of patches after another, as floats.
    positions: Vec<f32>,
    side: usize,
    up: Linear,
    down: Linear,
    min_patches: usize,
    max_patches: usize,
}

impl Phi4 {
    pub fn bind(projector: &Projector) -> Result<Phi4> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let width = settings.width;
        let vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::Gelu,
        )?;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let file = projector.gguf();
        let count = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side == 0 || side * side != count {
            return Err(Error::format(
                "the positions of the patches are not a square",
            ));
        }
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
        if matrix.cols != width {
            return Err(Error::format(
                "the positions of the patches have another width",
            ));
        }
        let mut positions = vec![0.0f32; count * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let hidden = file
            .tensor("mm.0.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.0.weight"))?;
        let area = common.patch_size * common.patch_size;
        let limit = |key: &str, default: usize| {
            file.get_usize(key)
                .map_or(default, |pixels| (pixels / area).max(1))
        };
        let (min_patches, max_patches) = (
            limit("clip.vision.image_min_pixels", MIN_PATCHES),
            limit("clip.vision.image_max_pixels", MAX_PATCHES),
        );
        if min_patches > max_patches {
            return Err(Error::format("the fewest patches are more than the most"));
        }
        Ok(Phi4 {
            common,
            vit,
            patches,
            positions,
            side,
            up: projector.linear("mm.0", hidden, width)?,
            down: projector.linear("mm.2", settings.output, hidden)?,
            min_patches,
            max_patches,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image, a row for each patch.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let (width, height) = self.size(image.width(), image.height());
        let resized = resize::resize(image, width, height, Filter::Bilinear);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        let positions = resize_positions(&self.positions, self.side, d, across, down);
        for (row, position) in x.chunks_mut(d).zip(positions.chunks(d)) {
            vit::add(row, position);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        let count = x.len() / d;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &x, d, &mut [(&self.up, &mut hidden)]);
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
            width: across,
            height: down,
        };
        Ok(Arc::new(Media::new(
            rows,
            self.down.rows,
            layout,
            media_id(projector, image),
        )?))
    }

    /// The size Microsoft's processor resizes an image to: as many whole
    /// patches as it has at most, or the fewest or most allowed where it
    /// has fewer or more.
    fn size(&self, width: usize, height: usize) -> (usize, usize) {
        let patch = self.common.patch_size;
        let count = ((width / patch) * (height / patch)).max(1);
        let target = count.clamp(self.min_patches, self.max_patches);
        naflex_size(width, height, patch, target)
    }
}

/// `get_image_size_for_max_num_patches` of SigLIP 2's processor, in double
/// precision as Python computes it: the largest scale, found by halving,
/// whose sides rounded up to whole patches give at most `max_patches`.
fn naflex_size(width: usize, height: usize, patch: usize, max_patches: usize) -> (usize, usize) {
    let step = patch as f64;
    let side = |scale: f64, size: usize| -> usize {
        let scaled = ((size as f64 * scale) / step).ceil() * step;
        scaled.max(step) as usize
    };
    const EPS: f64 = 1e-5;
    let (mut low, mut high) = (EPS / 10.0, 100.0f64);
    while high - low >= EPS {
        let scale = (low + high) / 2.0;
        let (w, h) = (side(scale, width), side(scale, height));
        let patches = (h as f64 / step) * (w as f64 / step);
        match patches <= max_patches as f64 {
            true => low = scale,
            false => high = scale,
        }
    }
    (side(low, width), side(low, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_sized_as_microsofts_processor_sizes_them() {
        // What `Siglip2ImageProcessorNoUpscale` gives, with patches of 16
        // and 256 to 3,600 of them: a whole count of patches kept, a small
        // image grown, a large one shrunk.
        let size = |width: usize, height: usize| {
            let count = ((width / 16) * (height / 16)).max(1);
            naflex_size(width, height, 16, count.clamp(MIN_PATCHES, MAX_PATCHES))
        };
        assert_eq!(size(640, 488), (640, 480));
        assert_eq!(size(654, 150), (640, 144));
        assert_eq!(size(100, 100), (256, 256));
        assert_eq!(size(4000, 3000), (1104, 832));
        assert_eq!(size(1100, 900), (1056, 864));
    }
}
