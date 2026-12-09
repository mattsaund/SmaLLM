//! Encoders of images: what each kind of projector does with an image, as
//! llama.cpp's `mtmd` does it.
//!
//! Every one prepares the image (resizes it, pads it or cuts it into
//! tiles), cuts it into patches that a convolution turns into rows, runs a
//! vision transformer (`vit.rs`) over them, and maps what comes out into the
//! language model's embeddings. They differ in each step:
//!
//! - **Gemma 3** (SigLIP): a square of 896 pixels, padded to keep the shape,
//!   in 64 by 64 patches with learned positions. The rows are averaged in
//!   squares of four by four, normalized, and projected: 256 rows, which
//!   attend to each other both ways in the language model.
//! - **Qwen2-VL, Qwen2.5-VL and Qwen3-VL**: in `qwen.rs`.

use std::sync::Arc;

use super::qwen::Qwen;
use super::resize::{self, Filter};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::image::Image;
use crate::model::{Layout, Linear, Matrix, Media};
use crate::tensor::TensorType;
use crate::tensor::f16::f32_to_f16;

/// An encoder of images, by the kind of its projector.
pub(crate) enum Vision {
    Gemma3(Gemma3),
    Qwen(Qwen),
}

impl Vision {
    /// Binds the image encoder of `projector`.
    pub fn bind(projector: &Projector) -> Result<Vision> {
        let settings = projector
            .settings(Kind::Image)
            .ok_or_else(|| Error::invalid("the file has no encoder of images"))?;
        match settings.projector.as_str() {
            "gemma3" => Ok(Vision::Gemma3(Gemma3::bind(projector)?)),
            // Qwen2.5-Omni's encoder of images is Qwen2.5-VL's.
            "qwen2vl_merger" | "qwen2.5vl_merger" | "qwen3vl_merger" | "qwen2.5o" => {
                Ok(Vision::Qwen(Qwen::bind(projector)?))
            }
            other => Err(Error::unsupported(format!(
                "images through the projector {other}"
            ))),
        }
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        match self {
            Vision::Gemma3(gemma) => gemma.output,
            Vision::Qwen(qwen) => qwen.output(),
        }
    }

    /// The pieces of an image: rows of media, and the markup around them.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let (begin, end) = projector.marks(Kind::Image);
        let mut pieces = Vec::new();
        if !begin.is_empty() {
            pieces.push(Piece::Markup(begin.to_string()));
        }
        match self {
            Vision::Gemma3(gemma) => pieces.push(Piece::Media(gemma.encode(projector, image)?)),
            Vision::Qwen(qwen) => pieces.push(Piece::Media(qwen.encode(projector, image)?)),
        }
        if !end.is_empty() {
            pieces.push(Piece::Markup(end.to_string()));
        }
        Ok(pieces)
    }
}

/// What every image encoder reads its settings from.
pub(crate) struct Common {
    pub image_size: usize,
    pub patch_size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Common {
    pub fn read(projector: &Projector) -> Result<Common> {
        let file = projector.gguf();
        let number = |key: &str| {
            file.get_usize(key)
                .filter(|&value| value > 0 && value <= 1 << 16)
                .ok_or_else(|| Error::format(format!("{key} is missing or out of range")))
        };
        let triple = |key: &str, default: f32| -> [f32; 3] {
            let array = file.get_array(key);
            std::array::from_fn(|i| {
                let value = array.as_ref().and_then(|a| a.number(i)).map(|v| v as f32);
                value.unwrap_or(default)
            })
        };
        let std = triple("clip.vision.image_std", 1.0);
        if std.iter().any(|&s| s == 0.0 || !s.is_finite()) {
            return Err(Error::format("the image's deviations are not usable"));
        }
        Ok(Common {
            image_size: number("clip.vision.image_size")?,
            patch_size: number("clip.vision.patch_size")?,
            mean: triple("clip.vision.image_mean", 0.0),
            std,
        })
    }
}

/// The convolution that turns patches into rows: a weight per output,
/// channel and pixel of a patch, and a bias.
struct PatchEmbedding {
    kernel: Linear,
    patch: usize,
}

impl PatchEmbedding {
    fn bind(projector: &Projector, width: usize, patch: usize) -> Result<PatchEmbedding> {
        let mut kernel = vit::matrix_of(projector, "v.patch_embd.weight", width)?;
        if kernel.matrix.cols != 3 * patch * patch {
            return Err(Error::format("the patch convolution has another size"));
        }
        kernel.bias = Some(projector.vector("v.patch_embd.bias", width)?);
        Ok(PatchEmbedding { kernel, patch })
    }

    /// The rows of the patches of planes of `width` by `height` floats, one
    /// plane per channel: patch after patch, a row of patches at a time.
    fn apply(
        &self,
        projector: &Projector,
        planes: &[f32],
        width: usize,
        height: usize,
    ) -> Vec<f32> {
        let p = self.patch;
        let (across, down) = (width / p, height / p);
        let cols = 3 * p * p;
        let mut patches = vec![0.0f32; across * down * cols];
        for (index, patch) in patches.chunks_mut(cols).enumerate() {
            let (px, py) = (index % across, index / across);
            for channel in 0..3 {
                let plane = &planes[channel * width * height..];
                for ky in 0..p {
                    let row = (py * p + ky) * width + px * p;
                    let at = (channel * p + ky) * p;
                    patch[at..at + p].copy_from_slice(&plane[row..row + p]);
                }
            }
        }
        let mut rows = vec![0.0f32; across * down * self.kernel.rows];
        vit::multiply(projector, &patches, cols, &mut [(&self.kernel, &mut rows)]);
        rows
    }
}

/// Gemma 3's encoder: SigLIP with a pooling projector.
pub(crate) struct Gemma3 {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned position of each patch.
    positions: Matrix,
    /// What the pooled rows are normalized with.
    soft_norm: Vec<f32>,
    /// The projection into the language model, stored the other way round
    /// in the file, so kept here as the multiply reads it.
    projection: Linear,
    projection_map: Mapping,
    /// Patches per side are averaged in squares of this side.
    pool: usize,
    output: usize,
}

impl Gemma3 {
    fn bind(projector: &Projector) -> Result<Gemma3> {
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
        let side = common.image_size / common.patch_size;
        let positions = vit::matrix_of(projector, "v.position_embd.weight", side * side)?.matrix;
        if positions.cols != width {
            return Err(Error::format(
                "the positions of the patches have another width",
            ));
        }
        let pool = projector
            .gguf()
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(4);
        if pool == 0 || side % pool != 0 {
            return Err(Error::format("the pooling does not divide the patches"));
        }
        let output = settings.output;
        let (projection, projection_map) =
            transposed(projector, "mm.input_projection.weight", width, output)?;
        Ok(Gemma3 {
            common,
            vit,
            patches,
            positions,
            soft_norm: projector.vector("mm.soft_emb_norm.weight", width)?,
            projection,
            projection_map,
            pool,
            output,
        })
    }

    /// The rows of an image: a grid of 16 by 16 that sees itself both ways.
    fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let size = self.common.image_size;
        let fitted = resize::fit_and_pad(image, size, size, Filter::Bilinear, [0, 0, 0]);
        let planes = resize::normalize(&fitted, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, size, size);
        let width = self.vit.width;
        let map = projector.gguf().mapping();
        let mut row = vec![0.0f32; width];
        for (index, patch) in x.chunks_mut(width).enumerate() {
            read_row(map, &self.positions, index, &mut row);
            vit::add(patch, &row);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        // Squares of patches averaged into one row each.
        let side = size / self.common.patch_size;
        let (pool, pooled_side) = (self.pool, side / self.pool);
        let mut pooled = vec![0.0f32; pooled_side * pooled_side * width];
        for (index, out) in pooled.chunks_mut(width).enumerate() {
            let (px, py) = (index % pooled_side, index / pooled_side);
            for ky in 0..pool {
                for kx in 0..pool {
                    let patch = (py * pool + ky) * side + px * pool + kx;
                    vit::add(out, &x[patch * width..(patch + 1) * width]);
                }
            }
            let count = (pool * pool) as f32;
            out.iter_mut().for_each(|value| *value /= count);
            vit::rms_norm(out, &self.soft_norm, self.vit.eps);
        }
        let mut rows = vec![0.0f32; pooled_side * pooled_side * self.output];
        let targets = &mut [(&self.projection, &mut rows[..])];
        projector.multiply_in(&self.projection_map, &pooled, width, targets);
        let layout = Layout::Grid {
            width: pooled_side,
            height: pooled_side,
        };
        let media = Media::new(rows, self.output, layout, media_id(projector, image))?;
        Ok(Arc::new(media.together(true)))
    }
}

/// Row `row` of a matrix of the file, as floats.
fn read_row(map: &Mapping, matrix: &Matrix, row: usize, out: &mut [f32]) {
    let start = matrix.offset + row * matrix.row_bytes;
    let bytes = &map.as_slice()[start..start + matrix.row_bytes];
    crate::tensor::quant::dequantize_row(matrix.ty, bytes, out);
}

/// A matrix the file stores as `inputs` rows of `outputs`, turned into one
/// of `outputs` rows of `inputs` that the multiply reads, in memory of its
/// own. Half floats stay half floats.
fn transposed(
    projector: &Projector,
    name: &str,
    inputs: usize,
    outputs: usize,
) -> Result<(Linear, Mapping)> {
    let stored = projector.linear(name.trim_end_matches(".weight"), inputs, outputs)?;
    let matrix = stored.matrix;
    let mut row = vec![0.0f32; outputs];
    let mut values = vec![0.0f32; inputs * outputs];
    let map = projector.gguf().mapping();
    for input in 0..inputs {
        read_row(map, &matrix, input, &mut row);
        for (output, &value) in row.iter().enumerate() {
            values[output * inputs + input] = value;
        }
    }
    let (ty, bytes): (TensorType, Vec<u8>) = match matrix.ty {
        TensorType::F16 => (
            TensorType::F16,
            values
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect(),
        ),
        _ => (
            TensorType::F32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    };
    let row_bytes = ty.row_bytes(inputs).expect("whole rows");
    let linear = Linear {
        matrix: Matrix {
            ty,
            rows: outputs,
            cols: inputs,
            offset: 0,
            row_bytes,
        },
        first_row: 0,
        rows: outputs,
        bias: None,
    };
    Ok((linear, Mapping::from_vec(bytes)))
}

/// The id of the rows an image makes: the image's, and the projector's, so
/// that another encoder's rows of the same image are told apart.
pub(crate) fn media_id(projector: &Projector, image: &Image) -> u64 {
    let file = projector.gguf();
    let kind = file.get_str("clip.projector_type").unwrap_or("");
    let mut id = image.id() ^ crate::model::hash_bytes(kind.as_bytes());
    id ^= (file.tensors().len() as u64).rotate_left(17);
    id ^= (file.mapping().len() as u64).rotate_left(41);
    crate::model::hash_bytes(&id.to_le_bytes())
}
