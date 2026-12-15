//! Inkling 2's encoder of images (`inkling2v`), as llama.cpp's `mtmd` runs
//! it.
//!
//! A ViT over the image at its own size. The image is padded at the right
//! and the bottom to whole squares of 2 by 2 patches with a value below
//! black, as Inkling's code pads before it rescales and normalizes in one
//! step, and is shrunk only where it would have more than 4,096 squares. A
//! class row, with a learned position of its own, goes before the patches,
//! whose learned positions, a square of 32 by 32, are resized to the image
//! with ggml's plain bilinear filter. The blocks have layer scales and a 2D
//! rope: the first half of a head turns by the patch's column and the
//! second by its line, both counted from one, and the class row by nothing.
//! Then the class row is dropped, the patches are merged in squares of 2 by
//! 2 side by side, and an exact GELU network maps each square to the
//! language model's width.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{
    Common, PatchEmbedding, bilinear_positions, media_id, merge_patches, read_row,
};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The base of the rotary angles.
const ROPE_BASE: f32 = 10_000.0;

/// The most merged squares of an image before it is shrunk, as llama.cpp
/// sets it.
const MAX_SQUARES: usize = 4096;

/// Inkling 2's encoder.
pub(crate) struct Inkling {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned positions of a square of `side` by `side` patches, a row
    /// of patches after another, as floats.
    positions: Vec<f32>,
    side: usize,
    /// The class row with its position added.
    class: Vec<f32>,
    up: Linear,
    down: Linear,
    /// Patches merged into a row, per side.
    merge: usize,
}

impl Inkling {
    pub fn bind(projector: &Projector) -> Result<Inkling> {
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
            Activation::GeluErf,
        )?;
        if vit.head_dim % 4 != 0 {
            return Err(Error::format(
                "a head does not split into two halves of pairs",
            ));
        }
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
        let mut class = projector.vector("v.class_embd", width)?;
        vit::add(
            &mut class,
            &projector.vector("v.class_position_embd.weight", width)?,
        );
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        if !(1..=8).contains(&merge) {
            return Err(Error::format("the merging of patches is out of range"));
        }
        let hidden = file
            .tensor("mm.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.1.weight"))?;
        Ok(Inkling {
            common,
            vit,
            patches,
            positions,
            side,
            class,
            up: projector.linear("mm.1", hidden, width * merge * merge)?,
            down: projector.linear("mm.2", settings.output, hidden)?,
            merge,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image, one for each square of patches.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let align = patch * self.merge;
        let fit = |side: usize| side.div_ceil(align) * align;
        let most = MAX_SQUARES * align * align;
        // Shrunk only where the padded image would be too large, which
        // bounds the rows: Inkling's own code never resizes.
        let shrunk;
        let image = match fit(image.width()) * fit(image.height()) > most {
            true => {
                let (width, height) = resize::kept_shape(
                    image.width(),
                    image.height(),
                    align,
                    align * align,
                    most,
                    false,
                );
                shrunk = resize::resize(image, width, height, Filter::Bilinear);
                &shrunk
            }
            false => image,
        };
        let (width, height) = (fit(image.width()), fit(image.height()));
        let planes = self.padded_planes(image, width, height);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        let mut patches = self.patches.apply(projector, &planes, width, height);
        let positions = bilinear_positions(&self.positions, self.side, d, across, down);
        for (row, position) in patches.chunks_mut(d).zip(positions.chunks(d)) {
            vit::add(row, position);
        }
        let mut x = Vec::with_capacity(patches.len() + d);
        x.extend_from_slice(&self.class);
        x.extend_from_slice(&patches);
        drop(patches);
        let rope = angles(across, down, self.vit.head_dim);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let merged = merge_patches(&x[d..], d, across, down, self.merge);
        drop(x);
        let cols = d * self.merge * self.merge;
        let count = merged.len() / cols;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &merged, cols, &mut [(&self.up, &mut hidden)]);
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
            width: across / self.merge,
            height: down / self.merge,
        };
        Ok(Arc::new(Media::new(
            rows,
            self.down.rows,
            layout,
            media_id(projector, image),
        )?))
    }

    /// The planes of `image` placed at the top left of `width` by `height`,
    /// the rest a value below black, normalized as Inkling's code does it in
    /// one step on pixels of 0 to 255: `(value - mean * 255) / (std * 255)`,
    /// the padding's value -1.
    fn padded_planes(&self, image: &Image, width: usize, height: usize) -> Vec<f32> {
        let (mean, std) = (self.common.mean, self.common.std);
        let mut planes = vec![0.0f32; 3 * width * height];
        let pixels = image.pixels();
        for channel in 0..3 {
            let (mean, std) = (mean[channel] * 255.0, std[channel] * 255.0);
            let plane = &mut planes[channel * width * height..(channel + 1) * width * height];
            for (y, line) in plane.chunks_mut(width).enumerate() {
                for (x, value) in line.iter_mut().enumerate() {
                    let raw = match x < image.width() && y < image.height() {
                        true => f32::from(pixels[(y * image.width() + x) * 3 + channel]),
                        false => -1.0,
                    };
                    *value = (raw - mean) / std;
                }
            }
        }
        planes
    }
}

/// The angles of the 2D rope of the class row and then a grid of `across` by
/// `down` patches: for a head of `head_dim`, the first half's pairs turn by
/// the patch's column and the second half's by its line, counted from one,
/// with the numbers of a pair next to each other, as ggml's `build_rope_2d`
/// computes them in single precision. The class row's are zero.
fn angles(across: usize, down: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 4;
    let step = ROPE_BASE.powf(-2.0 / (head_dim / 2) as f32);
    let mut out = Vec::with_capacity((across * down + 1) * head_dim);
    let mut push = |column: f32, line: f32| {
        for position in [column, line] {
            let mut theta = position;
            for _ in 0..pairs {
                out.push(theta.cos());
                out.push(theta.sin());
                theta *= step;
            }
        }
    };
    push(0.0, 0.0);
    for index in 0..across * down {
        push((index % across + 1) as f32, (index / across + 1) as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_class_row_turns_by_nothing_and_patches_from_one() {
        let rope = angles(3, 2, 8);
        // Eight floats a row: two pairs for the column, two for the line.
        assert_eq!(rope.len(), 7 * 8);
        assert_eq!(&rope[..8], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        // The last patch is column 3 and line 2: its first angle is 3.
        let last = &rope[6 * 8..];
        assert!((last[0] - 3.0f32.cos()).abs() < 1e-6 && (last[1] - 3.0f32.sin()).abs() < 1e-6);
        assert!((last[4] - 2.0f32.cos()).abs() < 1e-6 && (last[5] - 2.0f32.sin()).abs() < 1e-6);
    }
}
