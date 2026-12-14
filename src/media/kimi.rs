//! Kimi-VL's encoder of images (`kimivl`), MoonViT, as llama.cpp's `mtmd`
//! runs it.
//!
//! The image keeps its shape, resized with a bicubic filter so that its
//! sides are whole squares of 2 by 2 patches of 14 pixels and it has 8 to
//! 1,024 of them, and padded to keep its proportions. A convolution makes
//! each patch a row, and the learned positions, a table of 64 by 64, are
//! resized to the image and added. The blocks are a ViT with layer norms
//! and a GELU network, and queries and keys turn by the patch's column in
//! the first half of each head and by its line in the second, with the
//! numbers of a pair next to each other. Squares of 2 by 2 rows are put side
//! by side, each row of them normalized, and a GELU network makes the
//! language model's rows, between `<|media_start|>` and `<|media_end|>`.

use std::sync::Arc;

use super::pixtral::two_axis_angles;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row, resize_positions};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The base of the rotary angles.
const ROPE_BASE: f32 = 10_000.0;

/// Kimi-VL's encoder of images.
pub(crate) struct KimiVision {
    common: Common,
    patches: PatchEmbedding,
    /// The learned positions, `side` by `side`.
    positions: Vec<f32>,
    side: usize,
    vit: Vit,
    merge: usize,
    norm: Norm,
    up: Linear,
    down: Linear,
    min_pixels: usize,
    max_pixels: usize,
}

impl KimiVision {
    pub fn bind(projector: &Projector) -> Result<KimiVision> {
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
        let merge = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(2);
        if !(1..=4).contains(&merge) {
            return Err(Error::format("the merge of patches is out of range"));
        }
        let merged = width * merge * merge;
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let hidden = rows("mm.1.weight")?;
        let output = rows("mm.2.weight")?;
        let area = common.patch_size * common.patch_size * merge * merge;
        Ok(KimiVision {
            norm: projector.norm("mm.input_norm", width)?,
            up: projector.linear("mm.1", hidden, merged)?,
            down: projector.linear("mm.2", output, hidden)?,
            min_pixels: 8 * area,
            max_pixels: 1024 * area,
            common,
            patches,
            positions,
            side,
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
        let align = patch * self.merge;
        let (width, height) = resize::kept_shape(
            image.width(),
            image.height(),
            align,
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
        let rope = two_axis_angles(across, down, d / self.vit.heads, ROPE_BASE, true);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let mut merged = merge_patches(&x, d, across, down, self.merge);
        // Each patch's row of the squares normalized on its own.
        let input = merged.clone();
        vit::layer_norm_rows(projector, &input, &self.norm, 1e-5, &mut merged);
        let cols = d * self.merge * self.merge;
        let count = merged.len() / cols;
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; count * hidden];
        vit::multiply(projector, &merged, cols, &mut [(&self.up, &mut up)]);
        let ones = vec![1.0f32; hidden];
        for row in up.chunks_mut(hidden) {
            projector.kernels().gelu_mul(row, &ones);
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
