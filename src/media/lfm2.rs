//! LFM2-VL's encoder of images (`lfm2`), as llama.cpp's `mtmd` runs it.
//!
//! SigLIP 2 at the image's own size. The image is resized, as
//! `Lfm2VlImageProcessor` does, so that its sides are whole squares of
//! patches merged two by two, with between 64 and 256 such squares, and the
//! learned positions of a square of patches are resized to its grid. An
//! image too large for that is also cut into tiles of 512 pixels, each
//! encoded alone after the text that names its row and column, and the
//! whole image comes after them as a thumbnail. The patches of each picture
//! are merged in squares, normalized and projected through a GELU network.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row, resize_positions};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// How large images are cut into tiles: the file's settings, or those of
/// `Lfm2VlImageProcessor` for files made before they were written.
struct Tiles {
    /// The fewest and most tiles of an image.
    fewest: usize,
    most: usize,
    /// The side of a tile, in pixels.
    size: usize,
    /// How many times the most pixels an image may have before it is cut.
    tolerance: f64,
}

/// LFM2-VL's encoder.
pub(crate) struct Lfm2 {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned positions of a square of `side` by `side` patches, a row
    /// of patches after another, as floats.
    positions: Vec<f32>,
    side: usize,
    /// Patches merged into a row, per side.
    scale: usize,
    /// The norm before the projection. Some files have none.
    norm: Norm,
    up: Linear,
    down: Linear,
    tiles: Tiles,
    /// The fewest and most pixels an image is resized to: 64 and 256 merged
    /// squares of patches.
    min_pixels: f64,
    max_pixels: f64,
    filter: Filter,
    /// Resized as torchvision resizes, as the model was trained.
    torch: bool,
    /// D1-Omni's encoder (`d1omni_v`): the same tiles without the text
    /// that names them, and an exact GELU in the projector.
    d1: bool,
}

impl Lfm2 {
    pub fn bind(projector: &Projector) -> Result<Lfm2> {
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
        let scale = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(2);
        if !(1..=8).contains(&scale) {
            return Err(Error::format("the merging of patches is out of range"));
        }
        let merged = width * scale * scale;
        let optional = |name: &str| -> Result<Vec<f32>> {
            match file.tensor(name) {
                Some(_) => projector.vector(name, merged),
                None => Ok(Vec::new()),
            }
        };
        let norm = Norm {
            gain: optional("mm.input_norm.weight")?,
            bias: optional("mm.input_norm.bias")?,
        };
        let hidden = file
            .tensor("mm.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.1.weight"))?;
        let up = projector.linear("mm.1", hidden, merged)?;
        let down = projector.linear("mm.2", settings.output, hidden)?;
        let (filter, torch) = match file
            .get_str("clip.vision.image_resize_algo")
            .unwrap_or("bilinear")
        {
            "bilinear" => (Filter::Bilinear, true),
            "bicubic" => (Filter::Bicubic, true),
            "lanczos" => (Filter::Lanczos, false),
            other => {
                return Err(Error::unsupported(format!("images resized by {other}")));
            }
        };
        let read = |key: &str, default: usize| file.get_usize(key).unwrap_or(default);
        let tiles = Tiles {
            fewest: read("clip.vision.preproc_min_tiles", 2),
            most: read("clip.vision.preproc_max_tiles", 10),
            size: read("clip.vision.preproc_tile_size", 512),
            tolerance: file
                .get_f32("clip.vision.preproc_max_pixels_tolerance")
                .map_or(2.0, f64::from),
        };
        if tiles.fewest < 1 || tiles.fewest > tiles.most || tiles.most > 64 {
            return Err(Error::format("the tiles of an image are out of range"));
        }
        if tiles.size % (common.patch_size * scale) != 0 || tiles.size > 4096 {
            return Err(Error::format("a tile is not whole squares of patches"));
        }
        let area = (common.patch_size * common.patch_size * scale * scale) as f64;
        Ok(Lfm2 {
            common,
            vit,
            patches,
            positions,
            side,
            scale,
            norm,
            up,
            down,
            tiles,
            min_pixels: 64.0 * area,
            max_pixels: 256.0 * area,
            filter,
            torch,
            d1: settings.projector == "d1omni_v",
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The pieces of an image between `<|image_start|>` and `<|image_end|>`:
    /// the image alone, or its tiles, each after the text that names it,
    /// then the thumbnail after `<|img_thumbnail|>`.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let (width, height) = (image.width(), image.height());
        let (overview_width, overview_height) = self.smart_resize(width, height);
        let overview = self.resize(image, overview_width, overview_height);
        let id = media_id(projector, image);
        if !self.should_tile(width, height) {
            return Ok(vec![Piece::Media(
                self.picture(projector, &overview, id, 0)?,
            )]);
        }
        let (across, down) = self.grid(width, height);
        let tile = self.tiles.size;
        let refined = self.resize(image, across * tile, down * tile);
        let mut pieces = Vec::with_capacity(2 * across * down + 2);
        for y in 0..down {
            for x in 0..across {
                if !self.d1 {
                    pieces.push(Piece::Markup(format!(
                        "<|img_row_{}_col_{}|>",
                        y + 1,
                        x + 1
                    )));
                }
                let part = resize::crop(&refined, x * tile, y * tile, tile, tile);
                let index = 1 + y * across + x;
                pieces.push(Piece::Media(self.picture(projector, &part, id, index)?));
            }
        }
        if !self.d1 {
            pieces.push(Piece::Markup("<|img_thumbnail|>".to_string()));
        }
        pieces.push(Piece::Media(self.picture(projector, &overview, id, 0)?));
        Ok(pieces)
    }

    /// `image` resized as the model's processor resizes it.
    fn resize(&self, image: &Image, width: usize, height: usize) -> Image {
        match self.torch {
            true => resize::resize_torch(image, width, height, self.filter),
            false => resize::resize(image, width, height, self.filter),
        }
    }

    /// The size an image is resized to, as `smart_resize` computes it in
    /// double precision: sides of whole squares of merged patches, rounded
    /// half to even as Python rounds, then shrunk or grown in proportion to
    /// between the fewest and the most pixels.
    fn smart_resize(&self, width: usize, height: usize) -> (usize, usize) {
        let align = self.common.patch_size * self.scale;
        let (height, width, step) = (height as f64, width as f64, align as f64);
        let whole = |x: f64| align.max((x / step).round_ties_even() as usize * align);
        let (mut h_bar, mut w_bar) = (whole(height), whole(width));
        let pixels = (h_bar as f64) * (w_bar as f64);
        if pixels > self.max_pixels {
            let beta = (height * width / self.max_pixels).sqrt();
            h_bar = align.max((height / beta / step).floor() as usize * align);
            w_bar = align.max((width / beta / step).floor() as usize * align);
        } else if pixels < self.min_pixels {
            let beta = (self.min_pixels / (height * width)).sqrt();
            h_bar = (height * beta / step).ceil() as usize * align;
            w_bar = (width * beta / step).ceil() as usize * align;
        }
        (w_bar, h_bar)
    }

    /// Whether an image is cut into tiles: when it has more than the
    /// tolerance times the most pixels, its sides rounded to whole squares.
    fn should_tile(&self, width: usize, height: usize) -> bool {
        let align = self.common.patch_size * self.scale;
        let patch = self.common.patch_size;
        let round = |x: usize| {
            let squares = (x as f32 as f64 / align as f64).round_ties_even() as usize;
            patch.max(squares * align)
        };
        let pixels = round(height) as f64 * round(width) as f64;
        self.tiles.most > 1 && pixels > self.max_pixels * self.tiles.tolerance
    }

    /// The tiles across and down: of every layout of the fewest to the most
    /// tiles, from fewer to more, the one whose shape is nearest the
    /// image's. At the same distance a later layout wins where the image has
    /// more than half its pixels.
    fn grid(&self, width: usize, height: usize) -> (usize, usize) {
        let aspect = width as f64 / height as f64;
        let mut layouts: Vec<(usize, usize)> = Vec::new();
        for n in self.tiles.fewest..=self.tiles.most {
            for w in 1..=n {
                for h in 1..=n {
                    let count = w * h;
                    let fits = (self.tiles.fewest..=self.tiles.most).contains(&count);
                    if fits && !layouts.contains(&(w, h)) {
                        layouts.push((w, h));
                    }
                }
            }
        }
        layouts.sort_by_key(|&(w, h)| w * h);
        let area = width as f64 * height as f64;
        let tile = self.tiles.size as f64;
        let mut best = (f64::MAX, (1, 1));
        for (w, h) in layouts {
            let distance = (aspect - w as f64 / h as f64).abs();
            if distance < best.0 {
                best = (distance, (w, h));
            } else if distance == best.0 && area > 0.5 * tile * tile * (w * h) as f64 {
                best.1 = (w, h);
            }
        }
        best.1
    }

    /// The rows of one picture, the image or a tile, after the projection.
    fn picture(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let (width, height) = (image.width(), image.height());
        let patch = self.common.patch_size;
        let (across, down) = (width / patch, height / patch);
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let positions = self.positions_for(across, down);
        for (row, position) in x.chunks_mut(d).zip(positions.chunks(d)) {
            vit::add(row, position);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        let merged = merge_patches(&x, d, across, down, self.scale);
        let cols = d * self.scale * self.scale;
        // The norm where the file has one, as llama.cpp: the gains with it,
        // and the bias where there is one.
        let mut normed = vec![0.0f32; merged.len()];
        match self.norm.gain.is_empty() {
            false => vit::layer_norm_rows(projector, &merged, &self.norm, 1e-5, &mut normed),
            true => {
                normed.copy_from_slice(&merged);
                if !self.norm.bias.is_empty() {
                    for row in normed.chunks_mut(self.norm.bias.len()) {
                        vit::add(row, &self.norm.bias);
                    }
                }
            }
        }
        let count = merged.len() / cols;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &normed, cols, &mut [(&self.up, &mut hidden)]);
        let ones = vec![1.0f32; self.up.rows];
        let kernels = projector.kernels();
        for row in hidden.chunks_mut(self.up.rows) {
            match self.d1 {
                true => row
                    .iter_mut()
                    .for_each(|value| *value = super::whisper::gelu_exact(*value)),
                false => kernels.gelu_mul(row, &ones),
            }
        }
        let mut rows = vec![0.0f32; count * self.down.rows];
        let width_in = self.up.rows;
        vit::multiply(projector, &hidden, width_in, &mut [(&self.down, &mut rows)]);
        let layout = Layout::Grid {
            width: across.div_ceil(self.scale),
            height: down.div_ceil(self.scale),
        };
        let id =
            crate::model::hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.down.rows, layout, id)?))
    }

    /// The learned positions resized to a grid of `across` by `down`
    /// patches (see [`resize_positions`]).
    fn positions_for(&self, across: usize, down: usize) -> Vec<f32> {
        resize_positions(&self.positions, self.side, self.vit.width, across, down)
    }
}
