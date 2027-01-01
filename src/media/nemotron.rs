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
//!
//! Nemotron 3.5 Omni's encoder (`nemotron_omni`) reads an image at its own
//! size: its shape kept, sides of whole squares and pixels within the
//! file's fewest and most, as llama.cpp sizes it, and stretched to that
//! with a bicubic filter. Its table of positions is resized to the patches
//! bilinearly, its GELU is the exact one and the epsilon of its last RMS
//! norm is 10^-5. No weights of its model are published, so this follows
//! llama.cpp's port, and it is tested against it on random weights.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, bilinear_positions, media_id, read_row};
use super::vit::{self, Activation, End, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm, RowNorm};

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
    norm: Norm,
    up: Linear,
    down: Linear,
    /// The side of the table of positions.
    side: usize,
    /// Nemotron Omni's fewest and most pixels, for images read at their
    /// own size.
    omni: Option<(usize, usize)>,
}

impl NemotronVision {
    pub fn bind(projector: &Projector) -> Result<NemotronVision> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let omni = settings.projector == "nemotron_omni";
        let common = match omni {
            true => Common::read_unsized(projector)?,
            false => Common::read(projector)?,
        };
        let file = projector.gguf();
        let width = settings.width;
        let activation = match () {
            _ if omni => Activation::GeluErf,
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
        let count = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side == 0 || side * side != count {
            return Err(Error::format("the positions are not a square"));
        }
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
        let pixels = |key: &str| {
            file.get_usize(key)
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::format(format!("missing key: {key}")))
        };
        let omni = match omni {
            true => Some((
                pixels("clip.vision.image_min_pixels")?,
                pixels("clip.vision.image_max_pixels")?,
            )),
            false => None,
        };
        Ok(NemotronVision {
            side,
            omni,
            norm: Norm {
                gain: projector.vector("mm.model.mlp.0.weight", merged)?,
                bias: Vec::new(),
            },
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
        let patch = self.common.patch_size;
        let (picture, width, height) = match self.omni {
            Some((min, max)) => {
                let factor = patch * self.merge;
                let (w, h) =
                    resize::kept_shape(image.width(), image.height(), factor, min, max, false);
                (
                    resize::resize(projector.pool(), image, w, h, Filter::Bicubic),
                    w,
                    h,
                )
            }
            None => {
                let size = self.common.image_size;
                let square = resize::fit_and_pad(
                    projector.pool(),
                    image,
                    size,
                    size,
                    Filter::Bicubic,
                    [0, 0, 0],
                );
                (square, size, size)
            }
        };
        let planes = resize::normalize(&picture, self.common.mean, self.common.std);
        drop(picture);
        let mut patches = self.patches.apply(projector, &planes, width, height);
        let (across, down) = (width / patch, height / patch);
        let d = self.vit.width;
        let resized;
        let positions = match (across, down) == (self.side, self.side) {
            true => &self.positions,
            false => {
                resized = bilinear_positions(&self.positions, self.side, d, across, down);
                &resized
            }
        };
        for (row, position) in patches.chunks_mut(d).zip(positions.chunks(d)) {
            vit::add(row, position);
        }
        let mut x = self.registers.clone();
        x.extend_from_slice(&patches);
        let maps = (&self.up, Activation::ReluSquared, &self.down);
        let end = End {
            whole: Some(RowNorm {
                norm: &self.norm,
                rms: true,
                eps: match self.omni {
                    Some(_) => 1e-5,
                    None => 1e-6,
                },
            }),
            ..End::network(self.vit.blocks.len() - 1, self.merge * self.merge, maps)
        };
        // The registers go no further.
        let order = vit::squares(across, down, self.merge, self.registers.len() / d);
        let pass = Pass::default();
        let rows = self
            .vit
            .run_to_end(projector, x, &pass, Some(&order), end)?;
        let layout = Layout::Grid {
            width: across.div_ceil(self.merge),
            height: down.div_ceil(self.merge),
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}
