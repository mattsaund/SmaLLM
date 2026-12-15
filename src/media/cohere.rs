//! Command A's encoder of images (`cohere2v`), as transformers' Cohere 2
//! Vision runs it and llama.cpp's `mtmd` ports it.
//!
//! An image is cut into tiles of 512 pixels square: of the grids of at most
//! 12 tiles, the one that grows the image least, or where all of them
//! shrink it, the one that shrinks it least. The image is stretched to the
//! grid with torchvision's bicubic filter, as Cohere's processor resizes,
//! and where there is more than one tile, the whole image stretched to one
//! tile follows them. SigLIP reads each tile. Its patches are merged in
//! squares of 2 by 2, as Idefics3's pixel shuffle merges them, and a gated
//! SiLU network, whose first map gives the value and then the gate, makes
//! each the language model's row. Each tile's rows end with
//! `<|IMG_LINE_BREAK|>`, and the image is between `<|START_OF_IMG|>` and
//! `<|END_OF_IMG|>`.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Siglip, media_id, merge_patches};
use super::vit;
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// What ends the rows of each tile.
const LINE_BREAK: &str = "<|IMG_LINE_BREAK|>";

/// Command A's encoder of images.
pub(crate) struct Cohere {
    siglip: Siglip,
    /// Patches merged into a row, per side.
    scale: usize,
    /// The most tiles of an image.
    most: usize,
    up: Linear,
    down: Linear,
}

impl Cohere {
    pub fn bind(projector: &Projector) -> Result<Cohere> {
        let siglip = Siglip::bind(projector)?;
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let file = projector.gguf();
        let scale = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(2);
        if scale < 2 || siglip.side() % scale != 0 {
            return Err(Error::format("the merging of patches does not divide them"));
        }
        let most = file
            .get_usize("clip.vision.preproc_max_tiles")
            .unwrap_or(12);
        if !(1..=256).contains(&most) {
            return Err(Error::format("the most tiles of an image are out of range"));
        }
        let hidden = file
            .tensor("mm.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.1.weight"))?;
        if hidden % 2 != 0 {
            return Err(Error::format("the gated network does not split in halves"));
        }
        let merged = siglip.width() * scale * scale;
        Ok(Cohere {
            up: projector.linear("mm.1", hidden, merged)?,
            down: projector.linear("mm.2", settings.output, hidden / 2)?,
            siglip,
            scale,
            most,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The pieces of an image: each tile's rows and a line break, the
    /// whole image's last where there are tiles.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let tile = self.siglip.image_size();
        let (across, down) = grid(image.width(), image.height(), tile, self.most);
        let refined = resize::resize_torch(image, across * tile, down * tile, Filter::Bicubic);
        let mut tiles = Vec::with_capacity(across * down + 1);
        for y in 0..down {
            for x in 0..across {
                tiles.push(resize::crop(&refined, x * tile, y * tile, tile, tile));
            }
        }
        drop(refined);
        if tiles.len() > 1 {
            tiles.push(resize::resize_torch(image, tile, tile, Filter::Bicubic));
        }
        let id = media_id(projector, image);
        let mut pieces = Vec::with_capacity(2 * tiles.len());
        for (index, part) in tiles.iter().enumerate() {
            pieces.push(Piece::Media(self.tile(projector, part, id, index)?));
            pieces.push(Piece::Markup(LINE_BREAK.to_string()));
        }
        Ok(pieces)
    }

    /// The rows of one tile. `index` tells the tiles of an image apart.
    fn tile(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let side = self.siglip.side();
        let x = self.siglip.rows(projector, image)?;
        let merged = merge_patches(&x, self.siglip.width(), side, side, self.scale);
        drop(x);
        let cols = self.up.matrix.cols;
        let count = merged.len() / cols;
        let hidden = self.up.rows;
        let mut both = vec![0.0f32; count * hidden];
        vit::multiply(projector, &merged, cols, &mut [(&self.up, &mut both)]);
        drop(merged);
        // The value, then the gate.
        let half = hidden / 2;
        let mut gated = vec![0.0f32; count * half];
        for (out, row) in gated.chunks_mut(half).zip(both.chunks(hidden)) {
            let (value, gate) = row.split_at(half);
            for ((out, &value), &gate) in out.iter_mut().zip(value).zip(gate) {
                *out = gate / (1.0 + (-gate).exp()) * value;
            }
        }
        drop(both);
        let mut rows = vec![0.0f32; count * self.width()];
        vit::multiply(projector, &gated, half, &mut [(&self.down, &mut rows)]);
        let grid = side / self.scale;
        let layout = Layout::Grid {
            width: grid,
            height: grid,
        };
        let id =
            crate::model::hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.width(), layout, id)?))
    }
}

/// The tiles across and down Cohere's processor cuts an image of `width`
/// by `height` into, as its `get_optimal_tiled_canvas` picks them: of the
/// grids of at most `most` tiles, by count and then by width, the first
/// that grows the image least, or where every one shrinks it, the first
/// that shrinks it least.
fn grid(width: usize, height: usize, tile: usize, most: usize) -> (usize, usize) {
    let mut shrunk = (-1.0f64, (1, 1));
    let mut grown: Option<(f64, (usize, usize))> = None;
    for count in 1..=most {
        for across in (1..=count).filter(|across| count % across == 0) {
            let down = count / across;
            let scale =
                ((across * tile) as f64 / width as f64).min((down * tile) as f64 / height as f64);
            if scale < 1.0 {
                if scale > shrunk.0 {
                    shrunk = (scale, (across, down));
                }
            } else if grown.is_none_or(|(least, _)| scale < least) {
                grown = Some((scale, (across, down)));
            }
        }
    }
    grown.map_or(shrunk.1, |(_, grid)| grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_cut_as_cohere_cuts_them() {
        // A small image fits one tile.
        assert_eq!(grid(300, 200, 512, 12), (1, 1));
        // A photo of 640 by 488 needs some growth: two tiles across grow it
        // by 1.05, less than one tile down would need.
        assert_eq!(grid(640, 488, 512, 12), (2, 1));
        // A wide image takes a wide grid.
        assert_eq!(grid(2000, 500, 512, 12), (4, 1));
        // An image larger than 12 tiles can hold shrinks least in the grid
        // of its shape.
        assert_eq!(grid(8000, 6000, 512, 12), (4, 3));
    }
}
