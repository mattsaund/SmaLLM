//! Muse Glimmer's encoder of images (`muse-glimmer`, `muse-glimmer-1.5`), as
//! llama.cpp's `mtmd` runs it.
//!
//! The image is stretched with Pillow's Lanczos filter to the grid of
//! squares of 2 by 2 patches nearest its shape, at most 4,096 squares. The
//! learned positions, a square of 32 by 32, are resized to the grid with
//! ggml's plain bilinear filter, its height and width swapped as Muse's
//! trainer resizes them. Fifty blocks with norms before and after them turn
//! queries and keys by a 2D rope: the first half of a head by the patch's
//! column and the second by its line, both counted from one. Most blocks
//! attend within windows of 32 by 32 patches, and every fourth and the last
//! see the whole image. The patches of each square are then shuffled into
//! one row, each channel's four values together, and three maps with exact
//! GELUs between them take it to the language model's width.
//!
//! Version 1.5 resizes the positions as they are, and its files keep the two
//! kernels of the patches apart, one for each frame of a pair in a video. A
//! still image is both frames.

use std::ops::Range;
use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, bilinear_positions, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The base of the rotary angles.
const ROPE_BASE: f32 = 10_000.0;

/// The most merged squares of an image, as llama.cpp sets it.
const MAX_SQUARES: usize = 4096;

/// Every this many blocks, one sees the whole image, and so does the last.
const GLOBAL_EVERY: usize = 4;

/// Muse Glimmer's encoder.
pub(crate) struct Glimmer {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned positions of a square of `side` by `side` patches, a row
    /// of patches after another, as floats. `side` is also the side of a
    /// window of attention, in patches.
    positions: Vec<f32>,
    side: usize,
    /// Whether the positions are resized with height and width swapped.
    swapped: bool,
    /// The adapter, two maps with an exact GELU after each, and the
    /// language model's own map of images.
    maps: [Linear; 3],
    /// Patches merged into a row, per side.
    merge: usize,
}

impl Glimmer {
    pub fn bind(projector: &Projector) -> Result<Glimmer> {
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
        let mut patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let file = projector.gguf();
        // Files of the first version have the sum of both kernels.
        if file.tensor("v.patch_embd.weight.1").is_some() {
            patches = patches.with_second_frame(projector)?;
        }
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
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        if !(1..=8).contains(&merge) {
            return Err(Error::format("the merging of patches is out of range"));
        }
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let (first, second) = (rows("mm.0.weight")?, rows("mm.1.weight")?);
        let maps = [
            projector.linear("mm.0", first, width * merge * merge)?,
            projector.linear("mm.1", second, first)?,
            projector.linear("mm.2", settings.output, second)?,
        ];
        Ok(Glimmer {
            common,
            vit,
            patches,
            positions,
            side,
            swapped: settings.projector == "muse-glimmer",
            maps,
            merge,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.maps[2].rows
    }

    /// The rows of an image, one for each square of patches.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let square = patch * self.merge;
        let (squares_across, squares_down) = grid(
            image.width() as f64,
            image.height() as f64,
            MAX_SQUARES,
            square,
        );
        let (width, height) = (squares_across * square, squares_down * square);
        let resized = resize::resize(projector.pool(), image, width, height, Filter::Lanczos);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        let mut patches = self.patches.apply(projector, &planes, width, height);
        // Resized with the sides swapped, the table is read as `down` places
        // across and `across` down, and its rows taken in the image's order.
        let (columns, lines) = if self.swapped {
            (down, across)
        } else {
            (across, down)
        };
        let positions = bilinear_positions(&self.positions, self.side, d, columns, lines);
        for (row, position) in patches.chunks_mut(d).zip(positions.chunks(d)) {
            vit::add(row, position);
        }
        // The patches window by window, each window's line by line.
        let (order, ranges) = windows(across, down, self.side);
        let mut x = vec![0.0f32; patches.len()];
        for (row, &patch) in x.chunks_mut(d).zip(&order) {
            row.copy_from_slice(&patches[patch * d..(patch + 1) * d]);
        }
        drop(patches);
        let rope = angles(&order, across, self.vit.head_dim);
        let blocks = self.vit.blocks.len();
        let whole: Vec<bool> = (0..blocks)
            .map(|block| block + 1 == blocks || (block + 1) % GLOBAL_EVERY == 0)
            .collect();
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            windows: Some((&ranges, &whole)),
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        // Back to the image's order, then each square's patches shuffled into
        // one row, each channel's values side by side.
        let mut placed = vec![0.0f32; x.len()];
        for (row, &patch) in x.chunks(d).zip(&order) {
            placed[patch * d..(patch + 1) * d].copy_from_slice(row);
        }
        drop(x);
        let group = self.merge * self.merge;
        let count = squares_across * squares_down;
        let mut merged = vec![0.0f32; count * group * d];
        for (index, out) in merged.chunks_mut(group * d).enumerate() {
            let (sx, sy) = (index % squares_across, index / squares_across);
            for dy in 0..self.merge {
                for dx in 0..self.merge {
                    let place = dy * self.merge + dx;
                    let patch = (sy * self.merge + dy) * across + sx * self.merge + dx;
                    let row = &placed[patch * d..(patch + 1) * d];
                    for (channel, &value) in row.iter().enumerate() {
                        out[channel * group + place] = value;
                    }
                }
            }
        }
        drop(placed);
        let mut rows = merged;
        let mut cols = group * d;
        for (index, map) in self.maps.iter().enumerate() {
            let mut out = vec![0.0f32; count * map.rows];
            vit::multiply(projector, &rows, cols, &mut [(map, &mut out)]);
            if index < 2 {
                vit::activate(projector, Activation::GeluErf, &mut out);
            }
            (rows, cols) = (out, map.rows);
        }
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

/// The squares of `square` pixels across and down an image of `width` by
/// `height` is stretched to, as llama.cpp's `muse_glimmer_grid_size` picks
/// them: the image's own count, scaled down to at most `most` squares where
/// it has more, then of the counts rounded down and up the one whose shape
/// is nearest the image's, the more squares at a tie.
fn grid(width: f64, height: f64, most: usize, square: usize) -> (usize, usize) {
    let (mut down, mut across) = (height / square as f64, width / square as f64);
    let ratio = if down > 0.0 { across / down } else { 1.0 };
    if down * across > most as f64 {
        down = (most as f64 / ratio).sqrt();
        across = down * ratio;
    }
    let target = height / width;
    let mut best: Option<(usize, usize, f64)> = None;
    for lines in [down.floor() as usize, down.ceil() as usize] {
        for columns in [across.floor() as usize, across.ceil() as usize] {
            if lines < 1 || columns < 1 || lines * columns > most {
                continue;
            }
            let distance = (lines as f64 / columns as f64 - target).abs();
            let better = match best {
                None => true,
                Some((l, c, d)) => distance < d || (distance == d && lines * columns > l * c),
            };
            if better {
                best = Some((lines, columns, distance));
            }
        }
    }
    match best {
        Some((lines, columns, _)) => (columns, lines),
        None => (
            (across.round() as usize).max(1),
            (down.round() as usize).max(1),
        ),
    }
}

/// The patches of a grid of `across` by `down` in the order of windows of
/// `side` by `side`, window after window a line of windows at a time, each
/// window's patches line by line, and the ranges of the order each window
/// takes.
fn windows(across: usize, down: usize, side: usize) -> (Vec<usize>, Vec<Range<usize>>) {
    let mut order = Vec::with_capacity(across * down);
    let mut ranges = Vec::new();
    for wy in 0..down.div_ceil(side) {
        for wx in 0..across.div_ceil(side) {
            let start = order.len();
            for y in wy * side..((wy + 1) * side).min(down) {
                for x in wx * side..((wx + 1) * side).min(across) {
                    order.push(y * across + x);
                }
            }
            if order.len() > start {
                ranges.push(start..order.len());
            }
        }
    }
    (order, ranges)
}

/// The angles of the 2D rope of the patches of `order`, in a grid `across`
/// wide: for a head of `head_dim`, the first half's pairs turn by the
/// patch's column and the second half's by its line, counted from one, as
/// ggml's `build_rope_2d` computes them in single precision.
fn angles(order: &[usize], across: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 4;
    let step = ROPE_BASE.powf(-2.0 / (head_dim / 2) as f32);
    let mut out = Vec::with_capacity(order.len() * head_dim);
    for &patch in order {
        for position in [(patch % across + 1) as f32, (patch / across + 1) as f32] {
            let mut theta = position;
            for _ in 0..pairs {
                out.push(theta.cos());
                out.push(theta.sin());
                theta *= step;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_get_the_nearest_grid_of_squares() {
        // 640 by 488 in squares of 28: 22.9 by 17.4, nearest in shape 22 by
        // 17 of the four counts around it.
        assert_eq!(grid(640.0, 488.0, 4096, 28), (22, 17));
        // Too many squares: scaled down to at most 4,096.
        let (across, down) = grid(4000.0, 3000.0, 4096, 28);
        assert!(across * down <= 4096 && across > down);
    }

    #[test]
    fn windows_cover_the_grid_once() {
        let (order, ranges) = windows(5, 3, 2);
        assert_eq!(order.len(), 15);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..15).collect::<Vec<_>>());
        // Windows of 2 by 2, the last column and line narrower.
        assert_eq!(ranges.len(), 6);
        assert_eq!(&order[..4], &[0, 1, 5, 6]);
    }
}
