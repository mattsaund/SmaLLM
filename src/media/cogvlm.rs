//! CogVLM's encoder of images (`cogvlm`), EVA2-CLIP, as its model's code
//! (`visual.py`) runs it.
//!
//! The image is stretched to a square of the file's size with Pillow's
//! bicubic filter. A convolution makes each patch a row, a class row goes
//! before them, and each row gets its learned position. The blocks
//! normalize what attention and the network put out rather than what they
//! read, and the network's GELU is the exact one. The class row is dropped.
//! CogVLM2 then joins each square of 2 by 2 patches with a convolution of
//! stride 2 (`mm.patch_merger`, as GLM-4V's is named). A gated network makes
//! each row the language model's: a map, a layer norm, an exact GELU, then
//! SiLU of a gate times another map, and a map back. The file's `boi` row
//! goes before them and its `eoi` row after.
//!
//! The language model reads the rows with its blocks' visual experts and
//! places them as the model does (`Layout::Joined`): `boi` at a place of its
//! own, every patch at the next one. `eoi` is read as text is, with the
//! blocks' own maps, at the place after.
//!
//! llama.cpp departs in four places, and this follows the model: it puts the
//! class row after the patches, while the learned positions are those of
//! the class row first, its GELUs are the tanh form, it gives every row of
//! the image a place of its own, and its visual experts read `eoi` as well.
//! llama.cpp has no CogVLM2: its converter drops the convolution, and its
//! language model reads neither CogVLM2's key heads nor its rope base. The
//! converter fix in `tools/reference/standard.patch` makes its files.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Matrix, Media, Norm};

/// The epsilon of the projector's layer norm, PyTorch's default.
const NORM_EPS: f32 = 1e-5;

/// CogVLM's encoder of images.
pub(crate) struct CogVlm {
    common: Common,
    patches: PatchEmbedding,
    class: Vec<f32>,
    /// The learned positions, the class row's first.
    positions: Matrix,
    vit: Vit,
    /// CogVLM2's convolution of each 2 by 2 square, its weights in the
    /// order of a square's channels with their four places side by side.
    conv: Option<Linear>,
    fc: Linear,
    norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
    boi: Vec<f32>,
    eoi: Vec<f32>,
}

impl CogVlm {
    pub fn bind(projector: &Projector) -> Result<CogVlm> {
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
            Activation::GeluErf,
        )?;
        vit.norm_after = true;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let side = common.image_size / common.patch_size;
        let positions = vit::matrix_of(projector, "v.position_embd.weight", side * side + 1)?;
        if positions.matrix.cols != width {
            return Err(Error::format("the positions have another width"));
        }
        let file = projector.gguf();
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let conv = match file.tensor("mm.patch_merger.weight") {
            Some(_) => {
                let mut conv = vit::matrix_of(projector, "mm.patch_merger.weight", width)?;
                if conv.matrix.cols != width * 4 || side % 2 != 0 {
                    return Err(Error::format("CogVLM2's convolution is not 2 by 2"));
                }
                conv.bias = Some(projector.vector("mm.patch_merger.bias", width)?);
                Some(conv)
            }
            None => None,
        };
        let output = settings.output;
        let hidden = rows("mm.up.weight")?;
        Ok(CogVlm {
            conv,
            class: projector.vector("v.class_embd", width)?,
            positions: positions.matrix,
            fc: projector.linear("mm.model.fc", output, width)?,
            norm: projector.norm("mm.post_fc_norm", output)?,
            gate: projector.linear("mm.gate", hidden, output)?,
            up: projector.linear("mm.up", hidden, output)?,
            down: projector.linear("mm.down", output, hidden)?,
            boi: projector.vector("v.boi", output)?,
            eoi: projector.vector("v.eoi", output)?,
            common,
            patches,
            vit,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// CogVLM2's convolution: the rows of `x`, the patches line by line,
    /// become one row for each 2 by 2 square, the squares line by line.
    fn join(&self, projector: &Projector, conv: &Linear, x: &[f32]) -> Vec<f32> {
        let d = self.vit.width;
        let side = self.common.image_size / self.common.patch_size;
        let squares = squares(x, side, d);
        let mut joined = vec![0.0f32; squares.len() / (4 * d) * conv.rows];
        vit::multiply(projector, &squares, 4 * d, &mut [(conv, &mut joined)]);
        joined
    }

    /// The pieces of an image: `boi` and the patches' rows, read by the
    /// visual experts, then `eoi`, read as text is.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let size = self.common.image_size;
        let square = resize::resize(image, size, size, Filter::Bicubic);
        let planes = resize::normalize(&square, self.common.mean, self.common.std);
        drop(square);
        let d = self.vit.width;
        let patches = self.patches.apply(projector, &planes, size, size);
        drop(planes);
        // The class row first, then the patches, each with its position.
        let mut x = Vec::with_capacity(self.class.len() + patches.len());
        x.extend_from_slice(&self.class);
        x.extend_from_slice(&patches);
        drop(patches);
        let map = projector.gguf().mapping();
        let mut position = vec![0.0f32; d];
        for (index, row) in x.chunks_mut(d).enumerate() {
            read_row(map, &self.positions, index, &mut position);
            vit::add(row, &position);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        let joined = self
            .conv
            .as_ref()
            .map(|conv| self.join(projector, conv, &x[d..]));
        let x = joined.as_deref().unwrap_or(&x[d..]);
        let count = x.len() / d;
        let output = self.width();
        let mut mapped = vec![0.0f32; count * output];
        vit::multiply(projector, x, d, &mut [(&self.fc, &mut mapped)]);
        let mut normed = vec![0.0f32; mapped.len()];
        vit::layer_norm_rows(projector, &mapped, &self.norm, NORM_EPS, &mut normed);
        drop(mapped);
        normed
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let hidden = self.up.rows;
        let (mut gate, mut up) = (vec![0.0f32; count * hidden], vec![0.0f32; count * hidden]);
        vit::multiply(
            projector,
            &normed,
            output,
            &mut [(&self.gate, &mut gate), (&self.up, &mut up)],
        );
        drop(normed);
        for (gate, &up) in gate.iter_mut().zip(&up) {
            *gate = *gate / (1.0 + (-*gate).exp()) * up;
        }
        drop(up);
        let mut rows = Vec::with_capacity((count + 1) * output);
        rows.extend_from_slice(&self.boi);
        rows.resize((count + 1) * output, 0.0);
        vit::multiply(
            projector,
            &gate,
            hidden,
            &mut [(&self.down, &mut rows[output..])],
        );
        let id = media_id(projector, image);
        let image = Media::new(rows, output, Layout::Joined, id)?;
        let end = Media::new(self.eoi.clone(), output, Layout::Line, id ^ 0xe01)?;
        Ok(vec![
            Piece::Media(Arc::new(image)),
            Piece::Media(Arc::new(end)),
        ])
    }
}

/// The 2 by 2 squares of a grid of `side` by `side` rows of `d`, one row of
/// `4 d` for each, the squares line by line. Each channel's four values are
/// side by side, top left, top right, bottom left, bottom right, as a
/// convolution's weights of shape (out, in, 2, 2) are stored.
fn squares(x: &[f32], side: usize, d: usize) -> Vec<f32> {
    let half = side / 2;
    let mut squares = vec![0.0f32; half * half * 4 * d];
    for (square, out) in squares.chunks_mut(4 * d).enumerate() {
        let (line, column) = (square / half, square % half);
        for place in 0..4 {
            let patch = (2 * line + place / 2) * side + 2 * column + place % 2;
            let row = &x[patch * d..(patch + 1) * d];
            for (channel, &value) in row.iter().enumerate() {
                out[channel * 4 + place] = value;
            }
        }
    }
    squares
}

#[cfg(test)]
mod tests {
    use super::squares;

    #[test]
    fn squares_are_read_as_a_two_by_two_convolution_reads_them() {
        // A grid of 4 by 4 patches of 2 channels, each value its patch's
        // number and then its channel's.
        let (side, d) = (4, 2);
        let x: Vec<f32> = (0..side * side)
            .flat_map(|patch| [patch as f32, 100.0 + patch as f32])
            .collect();
        let out = squares(&x, side, d);
        assert_eq!(out.len(), 4 * 4 * d);
        // The square at line 1, column 0 holds patches 8, 9, 12 and 13.
        let square = &out[2 * 4 * d..3 * 4 * d];
        assert_eq!(square, [8.0, 9.0, 12.0, 13.0, 108.0, 109.0, 112.0, 113.0]);
    }
}
