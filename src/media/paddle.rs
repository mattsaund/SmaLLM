//! PaddleOCR-VL's encoder of images (`paddleocr`), as llama.cpp's `mtmd`
//! runs it.
//!
//! The image keeps its shape, resized with a bicubic filter so that its
//! sides are whole squares of 2 by 2 patches of 14 pixels and it has between
//! the pixels the file gives, and padded to keep its proportions. A
//! convolution makes each patch a row, and the learned positions, a table of
//! 27 by 27, are resized to the image and added. The blocks are SigLIP's,
//! and queries and keys turn by the patch's line in the first half of each
//! head and by its column in the second, in NEOX's layout. A layer norm of
//! each row, squares of 2 by 2 rows side by side and a GELU network make the
//! language model's rows, a grid its rope reads, between `<|IMAGE_START|>`
//! and `<|IMAGE_END|>`.

use std::sync::Arc;

use super::lfm3vl::vision_rope_angles;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row, resize_positions};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The base of the rotary angles.
const ROPE_BASE: f32 = 10_000.0;

/// Patches merged into a row, per side.
const MERGE: usize = 2;

/// PaddleOCR-VL's encoder of images.
pub(crate) struct PaddleVision {
    common: Common,
    patches: PatchEmbedding,
    /// The learned positions, `side` by `side`.
    positions: Vec<f32>,
    side: usize,
    vit: Vit,
    norm: Norm,
    up: Linear,
    down: Linear,
    /// The projector's activation, the blocks' own.
    activation: Activation,
    min_pixels: usize,
    max_pixels: usize,
}

impl PaddleVision {
    pub fn bind(projector: &Projector) -> Result<PaddleVision> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let activation = match () {
            _ if file.get_bool("clip.use_gelu") == Some(true) => Activation::Gelu,
            _ if file.get_bool("clip.use_silu") == Some(true) => Activation::Silu,
            _ => Activation::GeluQuick,
        };
        let vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            activation,
        )?;
        if (width / settings.heads) % 4 != 0 {
            return Err(Error::format("a head is not two halves of pairs"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let count = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side * side != count {
            return Err(Error::format("the positions are not a square"));
        }
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
        let mut positions = vec![0.0f32; count * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let hidden = rows("mm.1.weight")?;
        let output = rows("mm.2.weight")?;
        let min = file
            .get_usize("clip.vision.image_min_pixels")
            .unwrap_or(112_896);
        let max = file
            .get_usize("clip.vision.image_max_pixels")
            .unwrap_or(1_003_520);
        if min == 0 || max < min {
            return Err(Error::format("the image's pixel limits are not usable"));
        }
        Ok(PaddleVision {
            norm: projector.norm("mm.input_norm", width)?,
            up: projector.linear("mm.1", hidden, width * MERGE * MERGE)?,
            down: projector.linear("mm.2", output, hidden)?,
            activation,
            min_pixels: min,
            max_pixels: max,
            common,
            patches,
            positions,
            side,
            vit,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let (width, height) = resize::kept_shape(
            image.width(),
            image.height(),
            patch * MERGE,
            self.min_pixels,
            self.max_pixels,
            false,
        );
        let resized = resize::fit_and_pad(image, width, height, Filter::Bicubic, [0, 0, 0]);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        let positions = resize_positions(&self.positions, self.side, d, across, down);
        vit::add(&mut x, &positions);
        let rope = vision_rope_angles(across, down, d / self.vit.heads, ROPE_BASE);
        let pass = Pass {
            rope: Some(&rope),
            rope_parts: 1,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.norm, 1e-5, &mut normed);
        let merged = merge_patches(&normed, d, across, down, MERGE);
        let cols = d * MERGE * MERGE;
        let count = merged.len() / cols;
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; count * hidden];
        vit::multiply(projector, &merged, cols, &mut [(&self.up, &mut up)]);
        let ones = vec![1.0f32; hidden];
        for row in up.chunks_mut(hidden) {
            match self.activation {
                Activation::Gelu => projector.kernels().gelu_mul(row, &ones),
                Activation::Silu => projector.kernels().silu_mul(row, &ones),
                Activation::GeluQuick => row
                    .iter_mut()
                    .for_each(|value| *value /= 1.0 + (-1.702 * *value).exp()),
                Activation::GeluErf => row
                    .iter_mut()
                    .for_each(|value| *value = super::whisper::gelu_exact(*value)),
            }
        }
        let mut rows = vec![0.0f32; count * self.down.rows];
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut rows)]);
        let layout = Layout::Grid {
            width: across / MERGE,
            height: down / MERGE,
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}
