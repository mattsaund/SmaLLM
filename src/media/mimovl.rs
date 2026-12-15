//! MiMo-V2.5's encoder of images (`mimovl`), as its model's code
//! (`modeling_mimo_v2.py`) runs it and llama.cpp's `mtmd` ports it.
//!
//! The image is resized as Qwen2-VL's processor resizes it, to sides of
//! whole multiples of 32 within the file's fewest and most pixels, with
//! Pillow's bicubic filter. Its patches of 16 pixels go through both frames
//! of the video convolution, as a still image does, in squares of 2 by 2
//! (Qwen2.5-VL's order). The blocks have RMS norms, 32 heads of queries of
//! 64 and 8 of keys and values, Qwen's 2D rope and gated SiLU networks with
//! biases. Some blocks see the whole image. The others see a band of 64
//! rows before and after each row, some in the squares' order line by line
//! and some column by column, the image's squares turned for them. Those
//! have a bias per head on the score of the first row, which the model
//! calls its sinks. A layer norm, the squares merged into rows of four
//! patches, and an exact GELU network give the language model's rows.
//!
//! llama.cpp departs in three places, and this follows the model: its sinks
//! are an extra key that takes a share of each softmax, where the model adds
//! them to the first key's score; its last network has no biases; and its
//! GELU there is the tanh form.

use std::sync::Arc;

use super::qwen::rope_angles;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The epsilon of the layer norm before the merge.
const MERGE_EPS: f32 = 1e-6;

/// How a block attends, from the file's `wa_pattern_mode`.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The whole image.
    Whole,
    /// A band, with the squares line by line.
    Lines,
    /// A band, with the squares column by column.
    Columns,
}

/// MiMo-V2.5's encoder of images.
pub(crate) struct MimoVl {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    modes: Vec<Mode>,
    /// How far a row sees in the banded blocks.
    radius: usize,
    merge: usize,
    min_pixels: usize,
    max_pixels: usize,
    norm: Norm,
    up: Linear,
    down: Linear,
}

impl MimoVl {
    pub fn bind(projector: &Projector) -> Result<MimoVl> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read_unsized(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::Silu,
        )?;
        vit.rms = true;
        // The norm after the blocks is a layer norm, unlike theirs.
        let norm = vit
            .post_norm
            .take()
            .ok_or_else(|| Error::format("missing tensor: v.post_ln.weight"))?;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?
            .with_second_frame(projector)?;
        let list = file
            .get_array("clip.vision.wa_pattern_mode")
            .ok_or_else(|| Error::format("missing key: clip.vision.wa_pattern_mode"))?;
        if list.len() != settings.layers {
            return Err(Error::format(
                "the blocks' modes are not one for each block",
            ));
        }
        let modes = (0..list.len())
            .map(|at| match list.number(at) {
                Some(-1.0) => Ok(Mode::Whole),
                Some(0.0) => Ok(Mode::Lines),
                Some(1.0) => Ok(Mode::Columns),
                _ => Err(Error::format("a block's mode is unknown")),
            })
            .collect::<Result<Vec<_>>>()?;
        let radius = file
            .get_usize("clip.vision.window_size")
            .filter(|&radius| radius > 0)
            .ok_or_else(|| Error::format("missing key: clip.vision.window_size"))?;
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        if merge != 2 {
            return Err(Error::format("the squares of patches are not 2 by 2"));
        }
        let pixels = |key: &str| {
            file.get_usize(key)
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::format(format!("missing key: {key}")))
        };
        let merged = width * merge * merge;
        let hidden = file
            .tensor("mm.0.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.0.weight"))?;
        Ok(MimoVl {
            min_pixels: pixels("clip.vision.image_min_pixels")?,
            max_pixels: pixels("clip.vision.image_max_pixels")?,
            up: projector.linear("mm.0", hidden, merged)?,
            down: projector.linear("mm.2", settings.output, hidden)?,
            common,
            vit,
            patches,
            modes,
            radius,
            merge,
            norm,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image: a row for each square of 2 by 2 patches, line
    /// by line.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let m = self.merge;
        let (width, height) = resize::smart_size(
            image.width(),
            image.height(),
            patch * m,
            self.min_pixels,
            self.max_pixels,
        )?;
        let resized = resize::resize(image, width, height, Filter::Bicubic);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        drop(resized);
        let raster = self.patches.apply(projector, &planes, width, height);
        drop(planes);
        let (across, down) = (width / patch, height / patch);
        let (squares_across, squares_down) = (across / m, down / m);
        let d = self.vit.width;
        let unit = m * m;
        // The patches in squares, line by line: Qwen2.5-VL's order.
        let mut places = Vec::with_capacity(across * down);
        for sy in 0..squares_down {
            for sx in 0..squares_across {
                for dy in 0..m {
                    for dx in 0..m {
                        places.push((sx * m + dx, sy * m + dy));
                    }
                }
            }
        }
        let mut x = vec![0.0f32; raster.len()];
        for (row, &(px, py)) in x.chunks_mut(d).zip(&places) {
            let at = (py * across + px) * d;
            row.copy_from_slice(&raster[at..at + d]);
        }
        drop(raster);
        // The squares column by column: the square at line r and column c
        // goes to place c times the lines plus r.
        let squares = squares_across * squares_down;
        let turned: Vec<usize> = (0..squares)
            .map(|at| {
                let (column, line) = (at / squares_down, at % squares_down);
                line * squares_across + column
            })
            .collect();
        let turned_places: Vec<(usize, usize)> = turned
            .iter()
            .flat_map(|&square| places[square * unit..(square + 1) * unit].iter().copied())
            .collect();
        let head_dim = self.vit.head_dim;
        let by_lines = rope_angles(&places, head_dim);
        let by_columns = rope_angles(&turned_places, head_dim);
        let banded: Vec<bool> = self.modes.iter().map(|&mode| mode != Mode::Whole).collect();
        // Runs of blocks of the same order, the squares turned between.
        let mut columns = false;
        let mut start = 0;
        while start < self.modes.len() {
            let turn = self.modes[start] == Mode::Columns;
            let end = (start..self.modes.len())
                .find(|&at| (self.modes[at] == Mode::Columns) != turn)
                .unwrap_or(self.modes.len());
            if turn != columns {
                x = reorder(&x, &turned, d * unit, !turn);
                columns = turn;
            }
            let pass = Pass {
                rope: Some(match columns {
                    true => &by_columns,
                    false => &by_lines,
                }),
                rope_parts: 1,
                band: Some((self.radius, &banded)),
                blocks: Some(start..end),
                ..Pass::default()
            };
            self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
            start = end;
        }
        if columns {
            x = reorder(&x, &turned, d * unit, true);
        }
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.norm, MERGE_EPS, &mut normed);
        drop(x);
        // Each square's four patches side by side are one row.
        let cols = d * unit;
        let mut hidden = vec![0.0f32; squares * self.up.rows];
        vit::multiply(projector, &normed, cols, &mut [(&self.up, &mut hidden)]);
        drop(normed);
        hidden
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut rows = vec![0.0f32; squares * self.width()];
        vit::multiply(
            projector,
            &hidden,
            self.up.rows,
            &mut [(&self.down, &mut rows)],
        );
        let layout = Layout::Grid {
            width: squares_across,
            height: squares_down,
        };
        Ok(Arc::new(Media::new(
            rows,
            self.width(),
            layout,
            media_id(projector, image),
        )?))
    }
}

/// The squares of `x`, `size` floats each, turned to the order where the
/// square at place `at` is `turned[at]` of the order of lines, or back
/// where `back` is set.
fn reorder(x: &[f32], turned: &[usize], size: usize, back: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (at, &square) in turned.iter().enumerate() {
        let (to, from) = match back {
            false => (at, square),
            true => (square, at),
        };
        out[to * size..(to + 1) * size].copy_from_slice(&x[from * size..(from + 1) * size]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squares_turn_to_columns_and_back() {
        // Two lines of three squares, one float each: by columns, the first
        // column's two squares come first.
        let (across, down) = (3, 2);
        let turned: Vec<usize> = (0..across * down)
            .map(|at| (at % down) * across + at / down)
            .collect();
        let x = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0];
        let by_columns = reorder(&x, &turned, 1, false);
        assert_eq!(by_columns, [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
        assert_eq!(reorder(&by_columns, &turned, 1, true), x);
    }
}
