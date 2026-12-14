//! MiniCPM-V's encoder of images with its resampler (`resampler`), as
//! llama.cpp's `mtmd` runs it: MiniCPM-V 2.5 to 4.5 and MiniCPM-o 2.6.
//!
//! An image larger than a slice of 448 pixels is cut into slices: of the
//! grids of about as many slices as the image covers, at most nine, the one
//! whose shape is nearest the image's, and the image resized to whole
//! patches of each slice. The whole image, resized to about one slice with
//! its shape kept, comes first. Each piece goes through a SigLIP ViT whose
//! learned positions come from a table of 70 by 70 that the piece's patches
//! are spread over. A resampler then reads the patches with learned
//! queries: one attention whose keys carry 2D sine positions, a norm and a
//! map, a row for each query.
//!
//! The text around the pieces is MiniCPM-V's. The whole image goes between
//! `<image>` and `</image>`, each slice between `<slice>` and `</slice>`,
//! and a line break comes after each row of slices but the last. MiniCPM-V
//! 2.5 puts all the slices between `<slice>` and `</slice>`, each between
//! `<image>` and `</image>`.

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
    /// MiniCPM-V 2.5's text around the slices rather than 2.6's.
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

    /// The pieces of an image: the whole of it, then its slices where it is
    /// larger than one, with MiniCPM-V's text around them.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let size = self.common.image_size;
        let align = self.common.patch_size;
        let (width, height) = (image.width(), image.height());
        let id = media_id(projector, image);
        let markup = |text: &str| Piece::Markup(text.to_string());
        let mut pieces = Vec::new();
        if width <= size && height <= size {
            let overview = resize::resize(image, size, size, Filter::Bicubic);
            pieces.push(markup("<image>"));
            pieces.push(Piece::Media(self.piece(projector, &overview, id, 0)?));
            pieces.push(markup("</image>"));
            return Ok(pieces);
        }
        let (overview_width, overview_height) = best_resize(width, height, size, align, false);
        let overview = resize::resize(image, overview_width, overview_height, Filter::Bicubic);
        pieces.push(markup("<image>"));
        pieces.push(Piece::Media(self.piece(projector, &overview, id, 0)?));
        pieces.push(markup("</image>"));
        // In single precision, as llama.cpp computes them.
        let log_ratio = (width as f32 / height as f32).ln();
        let ratio = width as f32 * height as f32 / (size * size) as f32;
        let multiple = ratio.ceil().min(self.max_slices as f32) as usize;
        let (across, down) = best_grid(self.max_slices, multiple, log_ratio);
        let (refined_width, refined_height) =
            refine_size(width, height, (across, down), size, align);
        let refined = resize::fit_and_pad(
            image,
            refined_width,
            refined_height,
            Filter::Bicubic,
            [0, 0, 0],
        );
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

/// `length` rounded to the nearest whole multiple of `align`, halves away
/// from zero, and at least one.
fn ensure_divide(length: usize, align: usize) -> usize {
    ((length as f64 / align as f64).round() as usize * align).max(align)
}

/// The size of about `size` by `size` pixels with the shape of `width` by
/// `height`, in whole multiples of `align`, as llama.cpp's `get_best_resize`
/// computes it in single precision. A smaller image keeps its size unless
/// `upscale` is set.
fn best_resize(
    width: usize,
    height: usize,
    size: usize,
    align: usize,
    upscale: bool,
) -> (usize, usize) {
    let (mut w, mut h) = (width, height);
    if w * h > size * size || upscale {
        let r = w as f32 / h as f32;
        h = (size as f32 / r.sqrt()) as usize;
        w = (h as f32 * r) as usize;
    }
    (ensure_divide(w, align), ensure_divide(h, align))
}

/// Of the grids of `multiple` slices and one more or fewer, never one nor
/// more than `most`, the one whose shape is nearest `log_ratio`, the log of
/// the image's width over its height. One by one where there are none.
fn best_grid(most: usize, multiple: usize, log_ratio: f32) -> (usize, usize) {
    let mut best = (1, 1);
    let mut least = f32::INFINITY;
    for count in [multiple.wrapping_sub(1), multiple, multiple + 1] {
        if count == 1 || count > most {
            continue;
        }
        for across in (1..=count).filter(|across| count % across == 0) {
            let down = count / across;
            let error = (f64::from(log_ratio) - (across as f64 / down as f64).ln()).abs() as f32;
            if error < least {
                (best, least) = ((across, down), error);
            }
        }
    }
    best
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
    let slice_width = ensure_divide(width, across) / across;
    let slice_height = ensure_divide(height, down) / down;
    let (best_width, best_height) = best_resize(slice_width, slice_height, size, align, true);
    (best_width * across, best_height * down)
}
