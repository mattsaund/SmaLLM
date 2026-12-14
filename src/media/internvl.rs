//! InternVL's encoder of images (`internvl`), as llama.cpp's `mtmd` runs it.
//!
//! An image larger than a tile (448 pixels) is fitted into the grid of
//! tiles that keeps most of it and wastes least, from one tile to twelve,
//! and padded to it; the tiles, and then the whole image squeezed into one
//! more, are encoded alone and follow each other inside `<img>` and
//! `</img>`. InternViT reads each with a class row in front and learned
//! positions, and blocks with layer scales. Squares of 2 by 2 patches are
//! merged side by side, normalized and projected through a GELU network.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// InternVL's encoder.
pub(crate) struct InternVl {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The class row, put before the patches.
    class: Vec<f32>,
    /// The learned positions: the class row's, then the patches', a line of
    /// patches after another.
    positions: Vec<f32>,
    /// Patches merged into a row, per side.
    scale: usize,
    norm: Norm,
    up: Linear,
    down: Linear,
    /// The tile grids an image may take, as llama.cpp lists them.
    grids: Vec<(usize, usize)>,
}

impl InternVl {
    pub fn bind(projector: &Projector) -> Result<InternVl> {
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
        // The 6B encoder of the largest models has RMS norms.
        vit.rms = width == 3200 && settings.layers == 45;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let file = projector.gguf();
        let class = projector.vector("v.class_embd", width)?;
        let side = common.image_size / common.patch_size;
        let count = side * side + 1;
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
        if scale < 1 || side % scale != 0 {
            return Err(Error::format("the merging of patches does not divide them"));
        }
        let merged = width * scale * scale;
        let norm = projector.norm("mm.model.mlp.0", merged)?;
        let hidden = file
            .tensor("mm.model.mlp.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.model.mlp.1.weight"))?;
        let up = projector.linear("mm.model.mlp.1", hidden, merged)?;
        let down = projector.linear("mm.model.mlp.3", settings.output, hidden)?;
        let fewest = file.get_usize("clip.vision.preproc_min_tiles").unwrap_or(1);
        let most = file
            .get_usize("clip.vision.preproc_max_tiles")
            .unwrap_or(12);
        if fewest < 1 || fewest > most || most > 64 {
            return Err(Error::format("the tiles of an image are out of range"));
        }
        // llama.cpp's `set_internvl_dhr_res_candidates`.
        let mut grids = Vec::new();
        for a in fewest..=most {
            let low = fewest.div_ceil(a).max(fewest);
            let high = (most / a).min(most);
            for b in low..=high {
                grids.push((a, b));
            }
        }
        Ok(InternVl {
            common,
            vit,
            patches,
            class,
            positions,
            scale,
            norm,
            up,
            down,
            grids,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The pieces of an image: its tiles, where it is larger than one, and
    /// then the whole image, with nothing between them.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let tile = self.common.image_size;
        let id = media_id(projector, image);
        let mut pieces = Vec::new();
        if image.width() > tile || image.height() > tile {
            let (across, down) = self.best_grid(image.width(), image.height());
            let refined = resize::fit_and_pad(
                image,
                across * tile,
                down * tile,
                Filter::Bicubic,
                [0, 0, 0],
            );
            for y in 0..down {
                for x in 0..across {
                    let part = resize::crop(&refined, x * tile, y * tile, tile, tile);
                    let index = 1 + y * across + x;
                    pieces.push(Piece::Media(self.tile(projector, &part, id, index)?));
                }
            }
        }
        let overview = resize::resize(image, tile, tile, Filter::Bicubic);
        pieces.push(Piece::Media(self.tile(projector, &overview, id, 0)?));
        Ok(pieces)
    }

    /// The grid of tiles that keeps most of the image, and of those the one
    /// that wastes least, as llava-1.6's `select_best_resolution` picks it.
    fn best_grid(&self, width: usize, height: usize) -> (usize, usize) {
        let tile = self.common.image_size;
        let (mut best, mut most_kept, mut least_wasted) = ((1, 1), 0, usize::MAX);
        for &(a, b) in &self.grids {
            let (cw, ch) = (a * tile, b * tile);
            let scale = (cw as f32 / width as f32).min(ch as f32 / height as f32);
            let (tw, th) = (
                (width as f32 * scale) as usize,
                (height as f32 * scale) as usize,
            );
            let kept = (tw * th).min(width * height);
            let wasted = (cw * ch).saturating_sub(kept);
            if kept > most_kept || (kept == most_kept && wasted < least_wasted) {
                (best, most_kept, least_wasted) = ((a, b), kept, wasted);
            }
        }
        best
    }

    /// The rows of one tile, after the projection.
    fn tile(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let size = self.common.image_size;
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let patch_rows = self.patches.apply(projector, &planes, size, size);
        let d = self.vit.width;
        let mut x = Vec::with_capacity(patch_rows.len() + d);
        x.extend_from_slice(&self.class);
        x.extend_from_slice(&patch_rows);
        for (row, position) in x.chunks_mut(d).zip(self.positions.chunks(d)) {
            vit::add(row, position);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        let side = size / self.common.patch_size;
        let merged = merge_patches(&x[d..], d, side, side, self.scale);
        let cols = d * self.scale * self.scale;
        let mut normed = vec![0.0f32; merged.len()];
        vit::layer_norm_rows(projector, &merged, &self.norm, 1e-5, &mut normed);
        let count = merged.len() / cols;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &normed, cols, &mut [(&self.up, &mut hidden)]);
        let ones = vec![1.0f32; self.up.rows];
        for row in hidden.chunks_mut(self.up.rows) {
            projector.kernels().gelu_mul(row, &ones);
        }
        let mut rows = vec![0.0f32; count * self.down.rows];
        let hidden_width = self.up.rows;
        vit::multiply(
            projector,
            &hidden,
            hidden_width,
            &mut [(&self.down, &mut rows)],
        );
        let grid = side / self.scale;
        let layout = Layout::Grid {
            width: grid,
            height: grid,
        };
        let id =
            crate::model::hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.down.rows, layout, id)?))
    }
}
