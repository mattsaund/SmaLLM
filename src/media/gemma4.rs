//! Gemma 4's encoder of images (`gemma4v`), as llama.cpp's `mtmd` runs it.
//!
//! The image keeps its shape, resized with Pillow's bicubic filter so that
//! its sides are whole squares of 3 by 3 patches of 16 pixels, between 70
//! and 1,120 such squares in all. Its pixels go from -1 to 1. A convolution
//! without bias makes each patch a row, which gets a learned position for
//! its column and one for its line. The blocks have RMS norms before and
//! after attention and the network, norms of each head's queries and keys,
//! values normalized without gains, scores that are not scaled, and every
//! map's input and output clamped to the limits the file gives. Queries and
//! keys turn by the patch's column in the first half of each head and by
//! its line in the second. Squares of 3 by 3 patches are averaged, scaled,
//! normalized and projected into the language model's embeddings.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Clamp, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The base of the rotary angles of Gemma 4's encoder.
const ROPE_BASE: f32 = 100.0;

/// Gemma 4's encoder of images.
pub(crate) struct Gemma4 {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned positions of the columns, then of the lines, as floats:
    /// `size` rows of the encoder's width each.
    positions: Vec<f32>,
    size: usize,
    /// Patches averaged into a row, per side.
    pool: usize,
    /// What the pooled rows are standardized by, where the file says.
    std_bias: Vec<f32>,
    std_scale: Vec<f32>,
    projection: Linear,
    projection_clamp: Option<Clamp>,
    /// The fewest and most pixels of a resized image.
    min_pixels: usize,
    max_pixels: usize,
}

impl Gemma4 {
    pub fn bind(projector: &Projector) -> Result<Gemma4> {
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
            Activation::Gelu,
        )?;
        vit.rms = true;
        vit.score_scale = Some(1.0);
        vit.value_norm = true;
        let head_dim = width / settings.heads;
        if head_dim % 4 != 0 {
            return Err(Error::format("a head is not two halves of pairs"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let file = projector.gguf();
        let table = file
            .tensor("v.position_embd.weight")
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let rows = table.rows();
        if rows % 2 != 0 || rows == 0 {
            return Err(Error::format("the positions are not two tables"));
        }
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", rows)?.matrix;
        if matrix.cols != width {
            return Err(Error::format("the positions have another width"));
        }
        let mut positions = vec![0.0f32; rows * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let pool = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(3);
        if !(1..=8).contains(&pool) {
            return Err(Error::format("the pooling is out of range"));
        }
        let optional = |name: &str| -> Result<Vec<f32>> {
            match file.tensor(name) {
                Some(_) => projector.vector(name, width),
                None => Ok(Vec::new()),
            }
        };
        let projection = projector.linear("mm.input_projection", settings.output, width)?;
        let square = common.patch_size * common.patch_size * pool * pool;
        Ok(Gemma4 {
            common,
            vit,
            patches,
            positions,
            size: rows / 2,
            pool,
            std_bias: optional("v.std_bias")?,
            std_scale: optional("v.std_scale")?,
            projection,
            projection_clamp: vit::clamp_of(projector, "mm.input_projection"),
            min_pixels: 70 * square,
            max_pixels: 1120 * square,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The rows of an image, between `<|image>` and `<image|>`.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let align = patch * self.pool;
        let (width, height) = resize::kept_shape(
            image.width(),
            image.height(),
            align,
            self.min_pixels,
            self.max_pixels,
            false,
        );
        let resized = resize::resize(projector.pool(), image, width, height, Filter::Bicubic);
        let (across, down) = (width / patch, height / patch);
        if across > self.size || down > self.size {
            return Err(Error::invalid("the image has more patches than positions"));
        }
        let mut planes = resize::normalize(&resized, self.common.mean, self.common.std);
        planes
            .iter_mut()
            .for_each(|value| *value = *value * 2.0 - 1.0);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        for (index, row) in x.chunks_mut(d).enumerate() {
            let (column, line) = (index % across, index / across);
            vit::add(row, &self.positions[column * d..(column + 1) * d]);
            let line = self.size + line;
            vit::add(row, &self.positions[line * d..(line + 1) * d]);
        }
        let rope = rope_angles(across, down, d / self.vit.heads);
        let pass = Pass {
            rope: Some(&rope),
            rope_parts: 2,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;

        // Squares of patches averaged, scaled, standardized and normalized.
        let pool = self.pool;
        let (out_across, out_down) = (across / pool, down / pool);
        let mut pooled = vec![0.0f32; out_across * out_down * d];
        let scale = (d as f32).sqrt();
        for (index, out) in pooled.chunks_mut(d).enumerate() {
            let (px, py) = (index % out_across, index / out_across);
            for ky in 0..pool {
                for kx in 0..pool {
                    let patch = (py * pool + ky) * across + px * pool + kx;
                    vit::add(out, &x[patch * d..(patch + 1) * d]);
                }
            }
            let count = (pool * pool) as f32;
            for value in out.iter_mut() {
                *value = *value / count * scale;
            }
            if !self.std_bias.is_empty() && !self.std_scale.is_empty() {
                let pairs = self.std_bias.iter().zip(&self.std_scale);
                for (value, (bias, std_scale)) in out.iter_mut().zip(pairs) {
                    *value = (*value - bias) * std_scale;
                }
            }
            let mean = out
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / d as f64;
            let factor = (1.0 / (mean + f64::from(self.vit.eps)).sqrt()) as f32;
            out.iter_mut().for_each(|value| *value *= factor);
        }
        let count = out_across * out_down;
        let mut rows = vec![0.0f32; count * self.projection.rows];
        let input = match self.projection_clamp {
            Some(clamp) => clamp.input(projector, &pooled),
            None => pooled.into(),
        };
        vit::multiply(projector, &input, d, &mut [(&self.projection, &mut rows)]);
        if let Some(clamp) = self.projection_clamp {
            clamp.output(projector, &mut rows);
        }
        let layout = Layout::Grid {
            width: out_across,
            height: out_down,
        };
        let media = Media::new(
            rows,
            self.projection.rows,
            layout,
            media_id(projector, image),
        )?;
        Ok(Arc::new(media))
    }
}

/// The angles of each patch's rope, as ggml computes them in single
/// precision: the first half of a head's pairs turn by the patch's column
/// and the second by its line, each half with its own frequencies.
fn rope_angles(across: usize, down: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 4;
    let scale = ROPE_BASE.powf(-2.0 / (head_dim / 2) as f32);
    let mut out = Vec::with_capacity(across * down * head_dim);
    for index in 0..across * down {
        let (column, line) = ((index % across) as f32, (index / across) as f32);
        for position in [column, line] {
            let mut theta = position;
            for _ in 0..pairs {
                out.push(theta.cos());
                out.push(theta.sin());
                theta *= scale;
            }
        }
    }
    out
}
