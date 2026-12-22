//! Llama 4's encoder of images (`llama4`).
//!
//! An image larger than a tile of 336 pixels is cut into tiles as Meta's
//! `VariableSizeImageTransform` cuts it. Of all grids of up to 16 tiles, it
//! takes the one that has to enlarge the image least, or to shrink it least.
//! The image goes to the top left of that grid with its shape and, where it
//! fits, its size kept, and the rest is black. The whole image, stretched to
//! one tile, comes after the tiles. Between them goes the text of Llama 4's
//! processor: a separator between the tiles of a line, another after each
//! line, and `<|image|>` before the whole image. An image that fits one tile
//! is enlarged to touch two of its edges, and there is nothing else.
//!
//! Each tile's patches go through a ViT with the class row last, learned
//! positions, layer norms before and after the blocks, and a 2D rope: the
//! first half of each head turns by the patch's column and the second by its
//! line, both counted from one, and the class row's by nothing. Squares of 2
//! by 2 patches are put side by side, line by line, and two GELU maps and a
//! projection make the language model's rows. This is as llama.cpp's `mtmd`
//! computes it, except for the order of the squares.
//!
//! llama.cpp cuts the tiles as it cuts LLaVA 1.6's: at most 3 by 3, the image
//! in the middle and always enlarged to fill them, with another filter. It
//! leaves out the separators too, and the last turn of Llama 4's pixel
//! shuffle, so its rows read the squares down each column. SmaLLM reads the
//! image as the model learned it.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, hash_bytes};

/// The base of the rotary angles.
const ROPE_BASE: f32 = 10_000.0;

/// The most tiles of an image, in a grid of any shape (`max_patches`).
const MOST_TILES: usize = 16;

/// Llama 4's encoder of images.
pub(crate) struct Llama4 {
    common: Common,
    patches: PatchEmbedding,
    /// The class row, put after the patches.
    class: Vec<f32>,
    /// The learned positions of the patches and then of the class row.
    positions: Vec<f32>,
    vit: Vit,
    /// Patches merged into a row, per side.
    merge: usize,
    up: Linear,
    down: Linear,
    projection: Linear,
}

impl Llama4 {
    pub fn bind(projector: &Projector) -> Result<Llama4> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let activation = match file.get_bool("clip.use_gelu") {
            Some(true) => Activation::Gelu,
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
        let side = common.image_size / common.patch_size;
        let merge = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(2);
        if merge == 0 || side % merge != 0 {
            return Err(Error::format("the merge of patches does not divide a tile"));
        }
        let count = side * side + 1;
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
        if matrix.cols != width {
            return Err(Error::format("the positions have another width"));
        }
        let mut positions = vec![0.0f32; count * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let hidden = rows("mm.model.mlp.1.weight")?;
        let inner = rows("mm.model.mlp.2.weight")?;
        Ok(Llama4 {
            class: projector.vector("v.class_embd", width)?,
            up: projector.linear("mm.model.mlp.1", hidden, width * merge * merge)?,
            down: projector.linear("mm.model.mlp.2", inner, hidden)?,
            projection: projector.linear("mm.model.fc", settings.output, inner)?,
            common,
            patches,
            positions,
            vit,
            merge,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The pieces of an image: its tiles where it is larger than one, and
    /// then the whole image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let size = self.common.image_size;
        let id = media_id(projector, image);
        let mut pieces = Vec::new();
        let markup = |text: &str| Piece::Markup(text.to_string());
        let (width, height) = (image.width(), image.height());
        let (across, down) = resize::grid_of_tiles(width, height, size, MOST_TILES);
        let (fitted_w, fitted_h) = fitted(width, height, (across, down), size);
        let refined = resize::on_canvas(
            &resize::resize(image, fitted_w, fitted_h, Filter::Bilinear),
            across * size,
            down * size,
        );
        // An image in one tile is the whole image already.
        let overview = if across * down == 1 {
            refined
        } else {
            for y in 0..down {
                for x in 0..across {
                    let part = resize::crop(&refined, x * size, y * size, size, size);
                    let index = 1 + y * across + x;
                    pieces.push(Piece::Media(self.tile(projector, &part, id, index)?));
                    if x + 1 < across {
                        pieces.push(markup("<|tile_x_separator|>"));
                    }
                }
                pieces.push(markup("<|tile_y_separator|>"));
            }
            resize::resize(image, size, size, Filter::Bilinear)
        };
        pieces.push(markup("<|image|>"));
        pieces.push(Piece::Media(self.tile(projector, &overview, id, 0)?));
        Ok(pieces)
    }

    /// The rows of one tile, a square of the encoder's size.
    fn tile(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let size = self.common.image_size;
        let side = size / self.common.patch_size;
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, size, size);
        let d = self.vit.width;
        let patches = x.len() / d;
        x.extend_from_slice(&self.class);
        vit::add(&mut x, &self.positions);
        let rope = angles(side, d / self.vit.heads);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        x.truncate(patches * d);
        // Squares of patches side by side, line by line, as Llama 4's pixel
        // shuffle orders them.
        let m = self.merge;
        let half = side / m;
        let cols = d * m * m;
        let mut merged = vec![0.0f32; patches * d];
        for line in 0..half {
            for column in 0..half {
                let out = &mut merged[(line * half + column) * cols..][..cols];
                for dy in 0..m {
                    for dx in 0..m {
                        let patch = (line * m + dy) * side + column * m + dx;
                        out[(dy * m + dx) * d..][..d].copy_from_slice(&x[patch * d..][..d]);
                    }
                }
            }
        }
        let count = patches / (m * m);
        let gelu = |rows: &mut [f32], width: usize| {
            let ones = vec![1.0f32; width];
            for row in rows.chunks_mut(width) {
                projector.kernels().gelu_mul(row, &ones);
            }
        };
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &merged, cols, &mut [(&self.up, &mut hidden)]);
        gelu(&mut hidden, self.up.rows);
        let mut inner = vec![0.0f32; count * self.down.rows];
        vit::multiply(
            projector,
            &hidden,
            self.up.rows,
            &mut [(&self.down, &mut inner)],
        );
        gelu(&mut inner, self.down.rows);
        let mut rows = vec![0.0f32; count * self.projection.rows];
        vit::multiply(
            projector,
            &inner,
            self.down.rows,
            &mut [(&self.projection, &mut rows)],
        );
        let id = hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
    }
}

/// The size an image of `width` by `height` gets in a grid of tiles of `tile`
/// pixels, across and down. It keeps its shape, and is not enlarged beyond
/// one tile. In double precision and rounded down, as Meta's code does it.
fn fitted(width: usize, height: usize, grid: (usize, usize), tile: usize) -> (usize, usize) {
    let most_w = width.max(tile).min(grid.0 * tile);
    let most_h = height.max(tile).min(grid.1 * tile);
    let scale_w = most_w as f64 / width as f64;
    let scale_h = most_h as f64 / height as f64;
    let scaled = |side: usize, scale: f64, most: usize| {
        let side = (side as f64 * scale).floor() as usize;
        side.clamp(1, most)
    };
    if scale_w < scale_h {
        (most_w, scaled(height, scale_w, most_h))
    } else {
        (scaled(width, scale_h, most_w), most_h)
    }
}

/// The angles of the 2D rope of a tile of `side` by `side` patches and then
/// the class row: for a head of `head_dim`, the first half's pairs turn by
/// the patch's column and the second half's by its line, counted from one,
/// with the numbers of a pair next to each other. The class row's are zero.
fn angles(side: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 4;
    let step = ROPE_BASE.powf(-2.0 / (head_dim / 2) as f32);
    let mut out = Vec::with_capacity((side * side + 1) * head_dim);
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
    for index in 0..side * side {
        push((index % side + 1) as f32, (index / side + 1) as f32);
    }
    push(0.0, 0.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid and the size in it of an image, as `encode` picks them.
    fn placed(width: usize, height: usize) -> ((usize, usize), (usize, usize)) {
        let grid = resize::grid_of_tiles(width, height, 336, MOST_TILES);
        (grid, fitted(width, height, grid, 336))
    }

    #[test]
    fn images_are_cut_as_metas_processor_cuts_them() {
        // What fits a tile is enlarged to it, and not more than that.
        assert_eq!(placed(300, 200), ((1, 1), (336, 224)));
        assert_eq!(placed(2, 900), ((1, 3), (2, 900)));
        // An image larger than a tile keeps its size where it can.
        assert_eq!(placed(640, 488), ((2, 2), (640, 488)));
        assert_eq!(placed(1000, 200), ((3, 1), (1000, 200)));
        // The grids are not only squares, and a large image is shrunk.
        assert_eq!(placed(1920, 1080), ((5, 3), (1680, 945)));
        assert_eq!(placed(8000, 100), ((16, 1), (5376, 67)));

        // For many sizes, the FNV-1a hash of what Meta's `get_best_fit` and
        // `get_max_res_without_distortion` find, computed in Python.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for width in (1..6000).step_by(37) {
            for height in (1..6000).step_by(41) {
                let (grid, size) = placed(width, height);
                for value in [grid.0, grid.1, size.0, size.1] {
                    hash = (hash ^ value as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        assert_eq!(hash, 0x88c7_9f4d_42c1_c4ca);
    }
}
