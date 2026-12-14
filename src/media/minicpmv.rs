//! MiniCPM-V's encoder of images with its resampler (`resampler`), as
//! llama.cpp's `mtmd` runs it: MiniCPM-V 2.5 to 4.5 and MiniCPM-o 2.6.
//!
//! An image is read as MiniCPM-V's own processor reads it. One that covers
//! no more than a slice of 448 by 448 pixels is resized to about that area
//! with its shape kept. A larger one is read whole at about that size, and
//! in slices: of the grids of about as many slices as it covers, at most
//! nine, the one whose shape is nearest its own, the image stretched to
//! whole patches of each slice. Each piece goes through a SigLIP ViT whose
//! learned positions come from a table of 70 by 70 that the piece's patches
//! are spread over. A resampler then reads the patches with learned
//! queries: one attention whose keys carry 2D sine positions, a norm and a
//! map, a row for each query.
//!
//! The text around the pieces is MiniCPM-V's. The image's number in the
//! prompt goes first, `<image_id>N</image_id>`, from 2.6 on. The whole image
//! goes between `<image>` and `</image>`, each slice between `<slice>` and
//! `</slice>`, and a line break comes after each row of slices but the last.
//! MiniCPM-V 2.5 puts all the slices between `<slice>` and `</slice>`, each
//! between `<image>` and `</image>`.
//!
//! llama.cpp departs from the processor for these versions: it slices any
//! image wider or taller than a slice, stretches a smaller one to a square,
//! pads the slices' image instead of stretching it, rounds halves away from
//! zero and leaves out the image's number. SmaLLM follows the processor.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Matrix, Media, Norm, hash_bytes};

/// The side of the table of learned positions.
const BUCKETS: usize = 70;

/// The width of a head of the resampler's attention.
const HEAD_DIM: usize = 128;

/// MiniCPM-V's encoder of images.
pub(crate) struct MiniCpmV {
    common: Common,
    patches: PatchEmbedding,
    vit: Vit,
    /// The learned positions, `BUCKETS` by `BUCKETS`, in the file.
    positions: Matrix,
    /// The resampler's queries, already normalized.
    queries: Vec<f32>,
    kv: Linear,
    kv_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    post_norm: Norm,
    projection: Linear,
    /// The frequencies of the keys' sine positions, a quarter of a row.
    omega: Vec<f32>,
    /// MiniCPM-V 2.5's text around the slices rather than 2.6's, which also
    /// puts the image's number first.
    old_slices: bool,
    max_slices: usize,
}

impl MiniCpmV {
    pub fn bind(projector: &Projector) -> Result<MiniCpmV> {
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
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let positions = vit::matrix_of(projector, "v.position_embd.weight", BUCKETS * BUCKETS)?;
        if positions.matrix.cols != width {
            return Err(Error::format("the positions have another width"));
        }
        let version = file.get_usize("clip.minicpmv_version").unwrap_or(2);
        if !matches!(version, 2..=6 | 100_045) {
            return Err(Error::unsupported(format!("MiniCPM-V's version {version}")));
        }
        let output = file
            .tensor("resampler.proj.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: resampler.proj.weight"))?;
        if output % HEAD_DIM != 0 || output % 4 != 0 {
            return Err(Error::format(
                "the resampler's heads do not divide its rows",
            ));
        }
        let count = file
            .tensor("resampler.query")
            .map(|tensor| tensor.n_elements() / output)
            .ok_or_else(|| Error::format("missing tensor: resampler.query"))?;
        let raw = projector.vector("resampler.query", count * output)?;
        let mut queries = vec![0.0f32; raw.len()];
        let query_norm = projector.norm("resampler.ln_q", output)?;
        vit::layer_norm_rows(projector, &raw, &query_norm, settings.eps, &mut queries);
        // In single precision, as llama.cpp fills them in.
        let quarter = output / 4;
        let omega = (0..quarter)
            .map(|i| 1.0 / 10_000f32.powf(i as f32 / quarter as f32))
            .collect();
        let linear = |name: &str, rows: usize, cols: usize| projector.linear(name, rows, cols);
        Ok(MiniCpmV {
            kv: linear("resampler.kv", output, width)?,
            kv_norm: projector.norm("resampler.ln_kv", output)?,
            q: linear("resampler.attn.q", output, output)?,
            k: linear("resampler.attn.k", output, output)?,
            v: linear("resampler.attn.v", output, output)?,
            out: linear("resampler.attn.out", output, output)?,
            post_norm: projector.norm("resampler.ln_post", output)?,
            projection: linear("resampler.proj", output, output)?,
            positions: positions.matrix,
            queries,
            omega,
            old_slices: version == 2,
            max_slices: file
                .get_usize("clip.vision.max_slice_nums")
                .unwrap_or(9)
                .max(1),
            common,
            patches,
            vit,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The pieces of an image: the whole of it, then its slices where it
    /// covers more than one, with MiniCPM-V's text around them.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let (size, patch) = (self.common.image_size, self.common.patch_size);
        let (width, height) = (image.width(), image.height());
        let id = media_id(projector, image);
        let markup = |text: &str| Piece::Markup(text.to_string());
        let grid = sliced_grid(width, height, size, self.max_slices);
        let mut pieces = Vec::new();
        if !self.old_slices {
            pieces.push(Piece::ImageId);
        }
        let (overview_width, overview_height) =
            best_resize(width as f64, height as f64, size, patch, grid.is_none());
        let overview = resize::resize(image, overview_width, overview_height, Filter::Bicubic);
        pieces.push(markup("<image>"));
        pieces.push(Piece::Media(self.piece(projector, &overview, id, 0)?));
        pieces.push(markup("</image>"));
        let Some((across, down)) = grid else {
            return Ok(pieces);
        };
        let (refined_width, refined_height) =
            refine_size(width, height, (across, down), size, patch);
        let refined = resize::resize(image, refined_width, refined_height, Filter::Bicubic);
        let (slice_width, slice_height) = (refined_width / across, refined_height / down);
        if self.old_slices {
            pieces.push(markup("<slice>"));
        }
        for y in 0..down {
            for x in 0..across {
                let part = resize::crop(
                    &refined,
                    x * slice_width,
                    y * slice_height,
                    slice_width,
                    slice_height,
                );
                let index = 1 + y * across + x;
                let (begin, end) = match self.old_slices {
                    true => ("<image>", "</image>"),
                    false => ("<slice>", "</slice>"),
                };
                pieces.push(markup(begin));
                pieces.push(Piece::Media(self.piece(projector, &part, id, index)?));
                pieces.push(markup(end));
            }
            if y + 1 < down {
                pieces.push(markup("\n"));
            }
        }
        if self.old_slices {
            pieces.push(markup("</slice>"));
        }
        Ok(pieces)
    }

    /// The rows of one piece of the image, whole patches a side: a row for
    /// each of the resampler's queries.
    fn piece(
        &self,
        projector: &Projector,
        image: &Image,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let (width, height) = (image.width(), image.height());
        let p = self.common.patch_size;
        let (across, down) = (width / p, height / p);
        let planes = resize::normalize(image, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        // Each patch's position in the table, its line and column spread
        // over the table's side.
        let map = projector.gguf().mapping();
        let mut position = vec![0.0f32; d];
        for (patch, row) in x.chunks_mut(d).enumerate() {
            let (line, column) = (patch / across, patch % across);
            let bucket =
                |at: usize, of: usize| (BUCKETS as f64 * at as f64 / of as f64).floor() as usize;
            let entry = bucket(line, down) * BUCKETS + bucket(column, across);
            read_row(map, &self.positions, entry, &mut position);
            vit::add(row, &position);
        }
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        let rows = self.resample(projector, &x, across);
        let id = hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
    }

    /// The resampler over the rows of the patches, `across` a line.
    fn resample(&self, projector: &Projector, x: &[f32], across: usize) -> Vec<f32> {
        let d = self.vit.width;
        let n = x.len() / d;
        let out_width = self.projection.rows;
        let mut mapped = vec![0.0f32; n * out_width];
        vit::multiply(projector, x, d, &mut [(&self.kv, &mut mapped)]);
        let mut values = vec![0.0f32; mapped.len()];
        vit::layer_norm_rows(projector, &mapped, &self.kv_norm, self.vit.eps, &mut values);
        // The keys' inputs: the values with each patch's sine position, the
        // sines and cosines of its column and then of its line.
        let quarter = self.omega.len();
        let mut keyed = values.clone();
        for (patch, row) in keyed.chunks_mut(out_width).enumerate() {
            let (line, column) = ((patch / across) as f32, (patch % across) as f32);
            for (i, &omega) in self.omega.iter().enumerate() {
                let (x, y) = (omega * column, omega * line);
                row[i] += x.sin();
                row[quarter + i] += x.cos();
                row[2 * quarter + i] += y.sin();
                row[3 * quarter + i] += y.cos();
            }
        }
        let count = self.queries.len() / out_width;
        let mut q = vec![0.0f32; count * out_width];
        vit::multiply(
            projector,
            &self.queries,
            out_width,
            &mut [(&self.q, &mut q)],
        );
        let (mut k, mut v) = (vec![0.0f32; n * out_width], vec![0.0f32; n * out_width]);
        vit::multiply(projector, &keyed, out_width, &mut [(&self.k, &mut k)]);
        vit::multiply(projector, &values, out_width, &mut [(&self.v, &mut v)]);
        let heads = out_width / HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let kernels = projector.kernels();
        let mut attended = vec![0.0f32; count * out_width];
        let mut scores = vec![0.0f32; n];
        for query in 0..count {
            for head in 0..heads {
                let at = head * HEAD_DIM;
                let qh = &q[query * out_width + at..][..HEAD_DIM];
                let mut top = f32::NEG_INFINITY;
                for (key, score) in scores.iter_mut().enumerate() {
                    *score = kernels.dot(qh, &k[key * out_width + at..][..HEAD_DIM]) * scale;
                    top = top.max(*score);
                }
                let mut sum = 0.0f32;
                for score in scores.iter_mut() {
                    *score = (*score - top).exp();
                    sum += *score;
                }
                let target = &mut attended[query * out_width + at..][..HEAD_DIM];
                for (key, &score) in scores.iter().enumerate() {
                    kernels.axpy(score / sum, &v[key * out_width + at..][..HEAD_DIM], target);
                }
            }
        }
        let mut outs = vec![0.0f32; count * out_width];
        vit::multiply(
            projector,
            &attended,
            out_width,
            &mut [(&self.out, &mut outs)],
        );
        let mut normed = vec![0.0f32; outs.len()];
        vit::layer_norm_rows(projector, &outs, &self.post_norm, self.vit.eps, &mut normed);
        let mut rows = vec![0.0f32; count * out_width];
        vit::multiply(
            projector,
            &normed,
            out_width,
            &mut [(&self.projection, &mut rows)],
        );
        rows
    }
}

/// `length` rounded to the nearest whole multiple of `align`, halves to
/// even as Python rounds them, and at least one.
fn ensure_divide(length: f64, align: usize) -> usize {
    ((length / align as f64).round_ties_even() as usize * align).max(align)
}

/// The size of about `size` by `size` pixels with the shape of `width` by
/// `height`, in whole multiples of `align`, as MiniCPM-V's processor's
/// `find_best_resize` computes it in double precision. A smaller image
/// keeps its size unless `upscale` is set.
fn best_resize(
    width: f64,
    height: f64,
    size: usize,
    align: usize,
    upscale: bool,
) -> (usize, usize) {
    let (mut w, mut h) = (width, height);
    if w * h > (size * size) as f64 || upscale {
        let r = w / h;
        h = (size as f64 / r.sqrt()).trunc();
        w = (h * r).trunc();
    }
    (ensure_divide(w, align), ensure_divide(h, align))
}

/// The grid of slices of an image of `width` by `height`, across and down,
/// as the processor's `get_sliced_grid` picks it: none where it covers no
/// more than one slice of `size`, and otherwise, of the grids of as many
/// slices as it covers and one more or fewer, never one nor more than
/// `most`, the one whose shape is nearest the image's.
fn sliced_grid(width: usize, height: usize, size: usize, most: usize) -> Option<(usize, usize)> {
    let log_ratio = (width as f64 / height as f64).ln();
    let ratio = (width * height) as f64 / (size * size) as f64;
    let multiple = (ratio.ceil() as usize).min(most);
    if multiple <= 1 {
        return None;
    }
    let mut best = (1, 1);
    let mut least = f64::INFINITY;
    for count in [multiple - 1, multiple, multiple + 1] {
        if count == 1 || count > most {
            continue;
        }
        for across in (1..=count).filter(|across| count % across == 0) {
            let down = count / across;
            let error = (log_ratio - (across as f64 / down as f64).ln()).abs();
            if error < least {
                (best, least) = ((across, down), error);
            }
        }
    }
    Some(best)
}

/// The size the image is resized to before it is cut into `grid` slices:
/// each slice about `size` a side with the image's shape, in whole
/// multiples of `align`.
fn refine_size(
    width: usize,
    height: usize,
    grid: (usize, usize),
    size: usize,
    align: usize,
) -> (usize, usize) {
    let (across, down) = grid;
    let slice_width = ensure_divide(width as f64, across) as f64 / across as f64;
    let slice_height = ensure_divide(height as f64, down) as f64 / down as f64;
    let (best_width, best_height) = best_resize(slice_width, slice_height, size, align, true);
    (best_width * across, best_height * down)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A size, as the processor gives it.
    type Size = (usize, usize);

    /// The overview's size, the grid and the slices' image's size.
    type Sizes = (Size, Option<Size>, Option<Size>);

    /// What MiniCPM-V 4's processor gives for each size of the test below,
    /// from its Python code run on them.
    const EXPECTED: [Sizes; 8] = [
        ((518, 392), Some((2, 1)), Some((728, 560))),
        ((490, 406), Some((2, 2)), Some((980, 812))),
        ((448, 448), None, None),
        ((630, 322), None, None),
        ((518, 392), None, None),
        ((448, 448), None, None),
        ((1148, 168), Some((4, 1)), Some((2296, 350))),
        ((518, 392), Some((2, 2)), Some((1036, 784))),
    ];

    #[test]
    fn images_are_sliced_as_the_processor_slices_them() {
        let cases = [
            (640, 488),
            (1100, 900),
            (336, 336),
            (600, 300),
            (400, 300),
            (448, 448),
            (2000, 300),
            (1023, 767),
        ];
        let expected = EXPECTED;
        for (&(width, height), want) in cases.iter().zip(expected) {
            let grid = sliced_grid(width, height, 448, 9);
            let overview = best_resize(width as f64, height as f64, 448, 14, grid.is_none());
            let refined = grid.map(|grid| refine_size(width, height, grid, 448, 14));
            assert_eq!((overview, grid, refined), want, "{width} by {height}");
        }
    }
}
