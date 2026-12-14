//! Nemotron's encoder of images (`nemotron_v2_vl`), as llama.cpp's `mtmd`
//! runs it for Nemotron Nano V2 VL and Nemotron 3 Nano Omni.
//!
//! The image is padded to a square and resized to 512 pixels a side with a
//! bicubic filter. A convolution makes each patch of 16 pixels a row, which
//! gets a learned position, and the rows of the registers, learned too, go
//! before the patches. The blocks are a plain ViT with layer norms and a
//! GELU network. The registers are left out after them, squares of 2 by 2
//! rows are put side by side, and an RMS norm and a network of squared ReLU
//! make the language model's rows.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// Nemotron's encoder of images.
pub(crate) struct NemotronVision {
    common: Common,
    patches: PatchEmbedding,
    /// The rows of the registers, before the patches.
    registers: Vec<f32>,
    /// A learned position for each patch.
    positions: Vec<f32>,
    vit: Vit,
    merge: usize,
    norm: Vec<f32>,
    up: Linear,
    down: Linear,
}

impl NemotronVision {
    pub fn bind(projector: &Projector) -> Result<NemotronVision> {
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
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let register_rows = file
            .tensor("v.class_embd")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .ok_or_else(|| Error::format("missing tensor: v.class_embd"))?;
        let registers = projector.vector("v.class_embd", register_rows * width)?;
        let side = common.image_size / common.patch_size;
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", side * side)?.matrix;
        if matrix.cols != width {
            return Err(Error::format("the positions have another width"));
        }
        let mut positions = vec![0.0f32; side * side * width];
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
        let hidden = rows("mm.model.mlp.1.weight")?;
        let output = rows("mm.model.mlp.3.weight")?;
        Ok(NemotronVision {
            norm: projector.vector("mm.model.mlp.0.weight", merged)?,
            up: projector.linear("mm.model.mlp.1", hidden, merged)?,
            down: projector.linear("mm.model.mlp.3", output, hidden)?,
            common,
            patches,
            registers,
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
        let size = self.common.image_size;
        let square = resize::fit_and_pad(image, size, size, Filter::Bicubic, [0, 0, 0]);
        let planes = resize::normalize(&square, self.common.mean, self.common.std);
        let mut patches = self.patches.apply(projector, &planes, size, size);
        let d = self.vit.width;
        for (row, position) in patches.chunks_mut(d).zip(self.positions.chunks(d)) {
            vit::add(row, position);
        }
        let mut x = self.registers.clone();
        x.extend_from_slice(&patches);
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        let side = size / self.common.patch_size;
        let merged = merge_patches(&x[self.registers.len()..], d, side, side, self.merge);
        let cols = d * self.merge * self.merge;
        let mut normed = merged;
        for row in normed.chunks_mut(cols) {
            vit::rms_norm(row, &self.norm, 1e-6);
        }
        let count = normed.len() / cols;
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; count * hidden];
        vit::multiply(projector, &normed, cols, &mut [(&self.up, &mut up)]);
        up.iter_mut().for_each(|value| {
            let relu = value.max(0.0);
            *value = relu * relu;
        });
        let mut rows = vec![0.0f32; count * self.down.rows];
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut rows)]);
        let grid = side.div_ceil(self.merge);
        let layout = Layout::Grid {
            width: grid,
            height: grid,
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}
