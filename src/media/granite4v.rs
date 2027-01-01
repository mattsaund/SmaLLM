//! Granite Vision 4.1's encoder of images (`granite4_vision`), as llama.cpp's
//! `mtmd` runs it.
//!
//! The image is read as a tile of 384 pixels stretched from the whole of
//! it, and as the tiles of the best grid among the file's, the image fitted
//! into the grid and padded with black. Each tile goes through SigLIP, and
//! the outputs of four of its blocks feed eight streams. Each stream
//! normalizes its block's rows and splits the 24 by 24 patches into 3 by 3
//! windows of 8 by 8. The queries of a window are 4 by 4 rows of the patches
//! shrunk to 12 by 12 (averaged in squares of 2 by 2, or every other patch
//! from an offset), with learned queries added, and a Q-Former layer lets
//! them read the window's patches, with learned positions added. A map
//! makes each query a row of the language model's width.
//!
//! A row of what comes out is the eight streams side by side: the first is
//! the language model's input, and the others are added in before some of
//! its blocks (Granite's deepstack). The whole image's rows come first,
//! then those of the grid line by line, without the lines and columns that
//! only cover the padding, and a learned newline row after each line.

use std::sync::Arc;

use super::granite::QFormerLayer;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The width of a head of the Q-Formers.
const HEAD_DIM: usize = 64;

/// A stream of the projector.
struct Stream {
    /// The block whose output it reads, and where its queries come from:
    /// the patches averaged in squares, or every other one from an offset.
    block: usize,
    offset: Option<usize>,
    norm: Norm,
    /// The learned positions of a window's patches, and its queries.
    positions: Vec<f32>,
    queries: Vec<f32>,
    query_norm: Norm,
    layer: QFormerLayer,
    out: Linear,
}

/// Granite Vision 4.1's encoder of images.
pub(crate) struct Granite4Vision {
    common: Common,
    patches: PatchEmbedding,
    positions: Vec<f32>,
    vit: Vit,
    streams: Vec<Stream>,
    /// The side of a window of patches, and of a window of queries.
    window: usize,
    query_side: usize,
    /// The learned row after each line of the grid, as wide as a stream.
    newline: Vec<f32>,
    resolutions: Vec<(usize, usize)>,
}

impl Granite4Vision {
    pub fn bind(projector: &Projector) -> Result<Granite4Vision> {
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
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            activation,
        )?;
        // llama.cpp reads the blocks' outputs before the last norm.
        vit.post_norm = None;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let side = common.image_size / common.patch_size;
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", side * side)?.matrix;
        let mut positions = vec![0.0f32; side * side * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let read = |key: &str| {
            file.get_usize(key)
                .ok_or_else(|| Error::format(format!("missing setting: {key}")))
        };
        let window = read("clip.vision.projector.window_side")?;
        let query_side = read("clip.vision.projector.query_side")?;
        if window == 0 || side % window != 0 || query_side == 0 {
            return Err(Error::format("the windows do not divide the patches"));
        }
        let numbers = |key: &str| -> Result<Vec<i64>> {
            let array = file
                .get_array(key)
                .ok_or_else(|| Error::format(format!("missing setting: {key}")))?;
            Ok((0..array.len())
                .map(|i| array.number(i).map_or(-1, |value| value as i64))
                .collect())
        };
        let layers = numbers("clip.vision.feature_layer")?;
        let offsets = numbers("clip.vision.projector.spatial_offsets")?;
        if layers.len() != offsets.len() || layers.is_empty() {
            return Err(Error::format("the streams' settings do not match"));
        }
        let new_side = side / window * query_side;
        let (enc_len, query_len) = (window * window, query_side * query_side);
        let output = settings.output;
        let mut streams = Vec::with_capacity(layers.len());
        for (index, (&layer, &offset)) in layers.iter().zip(&offsets).enumerate() {
            if layer < 0 || layer as usize >= settings.layers {
                return Err(Error::format("a stream reads a block that is not there"));
            }
            let offset = usize::try_from(offset).ok();
            if offset.is_some() && new_side * 2 != side {
                return Err(Error::format("a sampled stream does not halve the patches"));
            }
            let name = move |part: &str| format!("v.proj_blk.{index}.{part}");
            streams.push(Stream {
                block: layer as usize,
                offset,
                norm: projector.norm(&name("norm"), width)?,
                positions: projector.vector(&name("img_pos"), enc_len * width)?,
                queries: projector.vector(&name("query"), query_len * width)?,
                query_norm: projector.norm(&name("post_norm"), width)?,
                layer: QFormerLayer::bind(projector, name, width, width, width / HEAD_DIM, true)?,
                out: projector.linear(&name("linear"), output, width)?,
            });
        }
        let pinpoints = numbers("clip.vision.image_grid_pinpoints")?;
        let resolutions = pinpoints
            .chunks(2)
            .filter(|pair| pair.len() == 2 && pair[0] > 0 && pair[1] > 0)
            .map(|pair| (pair[0] as usize, pair[1] as usize))
            .collect::<Vec<_>>();
        if resolutions.is_empty() {
            return Err(Error::format("Granite Vision has no grids of tiles"));
        }
        Ok(Granite4Vision {
            newline: projector.vector("v.image_newline", output)?,
            common,
            patches,
            positions,
            vit,
            streams,
            window,
            query_side,
            resolutions,
        })
    }

    /// The width of the rows it makes: the streams side by side.
    pub fn width(&self) -> usize {
        self.newline.len() * self.streams.len()
    }

    /// The rows of an image: the whole image's, then the grid's with a
    /// newline row after each line.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let size = self.common.image_size;
        let (width, height) =
            resize::best_resolution(image.width(), image.height(), &self.resolutions);
        let (across, down) = (width / size, height / size);
        let overview = resize::resize(projector.pool(), image, size, size, Filter::Bicubic);
        let refined = resize::fit_and_pad(
            projector.pool(),
            image,
            width,
            height,
            Filter::Bicubic,
            [0, 0, 0],
        );
        let row_width = self.width();
        let out_side = size / self.common.patch_size / self.window * self.query_side;
        let mut rows = self.tile(projector, &overview)?;
        // The tiles' rows as one grid, line by line.
        let (grid_width, grid_height) = (across * out_side, down * out_side);
        let mut grid = vec![0.0f32; grid_width * grid_height * row_width];
        for ty in 0..down {
            for tx in 0..across {
                let part = resize::crop(&refined, tx * size, ty * size, size, size);
                let tile = self.tile(projector, &part)?;
                for line in 0..out_side {
                    for column in 0..out_side {
                        let at = (ty * out_side + line) * grid_width + tx * out_side + column;
                        grid[at * row_width..][..row_width].copy_from_slice(
                            &tile[(line * out_side + column) * row_width..][..row_width],
                        );
                    }
                }
            }
        }
        let (left, top, kept_width, kept_height) =
            unpad(grid_width, grid_height, image.width(), image.height());
        let newline: Vec<f32> = self
            .streams
            .iter()
            .flat_map(|_| self.newline.iter().copied())
            .collect();
        for line in top..top + kept_height {
            let start = (line * grid_width + left) * row_width;
            rows.extend_from_slice(&grid[start..start + kept_width * row_width]);
            rows.extend_from_slice(&newline);
        }
        let media = Media::new(rows, row_width, Layout::Line, media_id(projector, image))?;
        Ok(Arc::new(media))
    }

    /// The rows of one tile: the streams' rows side by side.
    fn tile(&self, projector: &Projector, image: &Image) -> Result<Vec<f32>> {
        let size = self.common.image_size;
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, size, size);
        vit::add(&mut x, &self.positions);
        let mut taps: Vec<usize> = self.streams.iter().map(|stream| stream.block).collect();
        taps.sort_unstable();
        taps.dedup();
        let mut outputs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(taps.len());
        let pass = Pass {
            taps: &taps,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |block, rows| {
            outputs.push((block, rows.to_vec()));
            Ok(())
        })?;
        let d = self.vit.width;
        let side = size / self.common.patch_size;
        let output = self.newline.len();
        let count = self.streams.len();
        let new_side = side / self.window * self.query_side;
        let mut rows = vec![0.0f32; new_side * new_side * count * output];
        for (index, stream) in self.streams.iter().enumerate() {
            let source = outputs
                .iter()
                .find(|(block, _)| *block == stream.block)
                .map(|(_, rows)| rows)
                .ok_or_else(|| Error::format("a stream's block was not read"))?;
            let out = self.stream(projector, stream, source, side, d);
            for (row, values) in out.chunks(output).enumerate() {
                rows[(row * count + index) * output..][..output].copy_from_slice(values);
            }
        }
        Ok(rows)
    }

    /// One stream's rows of a tile, `side` by `side` patches of `d`, in the
    /// order of the shrunk patches.
    fn stream(
        &self,
        projector: &Projector,
        stream: &Stream,
        h: &[f32],
        side: usize,
        d: usize,
    ) -> Vec<f32> {
        let mut x = vec![0.0f32; h.len()];
        vit::layer_norm_rows(projector, h, &stream.norm, self.vit.eps, &mut x);
        let (window, query_side) = (self.window, self.query_side);
        let windows = side / window;
        let new_side = windows * query_side;
        // The patches shrunk to `new_side` a side.
        let mut shrunk = vec![0.0f32; new_side * new_side * d];
        let step = side / new_side;
        for y in 0..new_side {
            for column in 0..new_side {
                let target = &mut shrunk[(y * new_side + column) * d..][..d];
                match stream.offset {
                    Some(offset) => {
                        let (dy, dx) = ((offset >> 1) & 1, offset & 1);
                        let at = (y * 2 + dy) * side + column * 2 + dx;
                        target.copy_from_slice(&x[at * d..][..d]);
                    }
                    None => {
                        for py in 0..step {
                            for px in 0..step {
                                let at = (y * step + py) * side + column * step + px;
                                vit::add(target, &x[at * d..][..d]);
                            }
                        }
                        let area = (step * step) as f32;
                        target.iter_mut().for_each(|value| *value /= area);
                    }
                }
            }
        }
        // Each window's patches and queries, the learned rows added.
        let (enc_len, query_len) = (window * window, query_side * query_side);
        let mut encoded = Vec::with_capacity(windows * windows * enc_len * d);
        let mut queries = Vec::with_capacity(windows * windows * query_len * d);
        for wy in 0..windows {
            for wx in 0..windows {
                for iy in 0..window {
                    for ix in 0..window {
                        let at = (wy * window + iy) * side + wx * window + ix;
                        let place = (iy * window + ix) * d;
                        encoded.extend(
                            x[at * d..][..d]
                                .iter()
                                .zip(&stream.positions[place..][..d])
                                .map(|(a, b)| a + b),
                        );
                    }
                }
                for iy in 0..query_side {
                    for ix in 0..query_side {
                        let at = (wy * query_side + iy) * new_side + wx * query_side + ix;
                        let place = (iy * query_side + ix) * d;
                        queries.extend(
                            shrunk[at * d..][..d]
                                .iter()
                                .zip(&stream.queries[place..][..d])
                                .map(|(a, b)| a + b),
                        );
                    }
                }
            }
        }
        let raw = queries.clone();
        vit::layer_norm_rows(projector, &raw, &stream.query_norm, 1e-12, &mut queries);
        stream
            .layer
            .run(projector, &mut queries, query_len, &encoded, enc_len, d);
        // Back from the windows to the order of the shrunk patches.
        let mut ordered = vec![0.0f32; queries.len()];
        for wy in 0..windows {
            for wx in 0..windows {
                for iy in 0..query_side {
                    for ix in 0..query_side {
                        let from = ((wy * windows + wx) * query_len + iy * query_side + ix) * d;
                        let to = ((wy * query_side + iy) * new_side + wx * query_side + ix) * d;
                        ordered[to..to + d].copy_from_slice(&queries[from..from + d]);
                    }
                }
            }
        }
        let output = stream.out.rows;
        let mut out = vec![0.0f32; new_side * new_side * output];
        vit::multiply(projector, &ordered, d, &mut [(&stream.out, &mut out)]);
        out
    }
}

/// The part of a grid of `width` by `height` rows that covers the image of
/// `image_width` by `image_height` fitted into it, as llama.cpp's
/// `mtmd_anyres_unpad` finds it: its first column and line, and its size.
fn unpad(
    width: usize,
    height: usize,
    image_width: usize,
    image_height: usize,
) -> (usize, usize, usize, usize) {
    if image_width as f32 / image_height as f32 > width as f32 / height as f32 {
        let kept =
            (image_height as f64 * width as f64 / image_width as f64 + 1e-7).floor() as usize;
        let top = height.saturating_sub(kept) / 2;
        (0, top, width, height - 2 * top)
    } else {
        let kept =
            (image_width as f64 * height as f64 / image_height as f64 + 1e-7).floor() as usize;
        let left = width.saturating_sub(kept) / 2;
        (left, 0, width - 2 * left, height)
    }
}
