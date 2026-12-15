//! PaddleOCR-VL's encoder of images (`paddleocr`), and dots.ocr's, which is
//! built much the same way (`dots_ocr`), as llama.cpp's `mtmd` runs them.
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
//!
//! dots.ocr's image is stretched to its size, with halves rounded to even as
//! Python rounds. It has no learned positions, RMS norms in its blocks and
//! after them, and an exact GELU in its network.
//!
//! dots3-note's (`dots3note_v`) is dots.ocr's, with experts in its later
//! blocks (see `vit.rs`). Its processor is Qwen2-VL's, which stretches the
//! image as dots.ocr's does. llama.cpp keeps the image's shape and pads it
//! instead, and rounds halves up.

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

/// PaddleOCR-VL's encoder of images, or dots.ocr's.
pub(crate) struct PaddleVision {
    common: Common,
    patches: PatchEmbedding,
    /// The learned positions, `side` by `side`, where there are some.
    positions: Option<(Vec<f32>, usize)>,
    vit: Vit,
    merge: usize,
    norm: Norm,
    norm_eps: f32,
    up: Linear,
    down: Linear,
    /// The projector's activation: the blocks' own, or an exact GELU.
    activation: Activation,
    min_pixels: usize,
    max_pixels: usize,
    /// dots.ocr's sizing: stretched, halves to even.
    dots: bool,
}

impl PaddleVision {
    pub fn bind(projector: &Projector) -> Result<PaddleVision> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read_unsized(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let activation = match () {
            _ if file.get_bool("clip.use_gelu") == Some(true) => Activation::Gelu,
            _ if file.get_bool("clip.use_silu") == Some(true) => Activation::Silu,
            _ => Activation::GeluQuick,
        };
        let dots = matches!(settings.projector.as_str(), "dots_ocr" | "dots3note_v");
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            activation,
        )?;
        if dots {
            // RMS norms, and the norm after the blocks is the projector's.
            vit.rms = true;
            vit.post_norm = Some(projector.norm("mm.post_norm", width)?);
        }
        if (width / settings.heads) % 4 != 0 {
            return Err(Error::format("a head is not two halves of pairs"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let positions = match file.tensor("v.position_embd.weight") {
            Some(tensor) => {
                let count = tensor.n_elements() / width.max(1);
                let side = (count as f64).sqrt() as usize;
                if side * side != count {
                    return Err(Error::format("the positions are not a square"));
                }
                let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
                let mut table = vec![0.0f32; count * width];
                for (index, row) in table.chunks_mut(width).enumerate() {
                    read_row(file.mapping(), &matrix, index, row);
                }
                Some((table, side))
            }
            None => None,
        };
        let merge = match dots {
            true => file
                .get_usize("clip.vision.projector.scale_factor")
                .or_else(|| file.get_usize("clip.vision.spatial_merge_size"))
                .unwrap_or(2),
            false => MERGE,
        };
        if !(1..=4).contains(&merge) {
            return Err(Error::format("the merge of patches is out of range"));
        }
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let (up_name, down_name) = match dots {
            true => ("mm.0", "mm.2"),
            false => ("mm.1", "mm.2"),
        };
        let hidden = rows(&format!("{up_name}.weight"))?;
        let output = rows(&format!("{down_name}.weight"))?;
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
            norm_eps: if dots { 1e-6 } else { 1e-5 },
            up: projector.linear(up_name, hidden, width * merge * merge)?,
            down: projector.linear(down_name, output, hidden)?,
            activation: if dots {
                Activation::GeluErf
            } else {
                activation
            },
            min_pixels: min,
            max_pixels: max,
            dots,
            common,
            patches,
            positions,
            vit,
            merge,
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
            patch * self.merge,
            self.min_pixels,
            self.max_pixels,
            self.dots,
        );
        let resized = match self.dots {
            true => resize::resize(image, width, height, Filter::Bicubic),
            false => resize::fit_and_pad(image, width, height, Filter::Bicubic, [0, 0, 0]),
        };
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        if let Some((table, side)) = &self.positions {
            let positions = resize_positions(table, *side, d, across, down);
            vit::add(&mut x, &positions);
        }
        let rope = vision_rope_angles(across, down, d / self.vit.heads, ROPE_BASE);
        let pass = Pass {
            rope: Some(&rope),
            rope_parts: 1,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.norm, self.norm_eps, &mut normed);
        let merged = merge_patches(&normed, d, across, down, self.merge);
        let cols = d * self.merge * self.merge;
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
            width: across.div_ceil(self.merge),
            height: down.div_ceil(self.merge),
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}
