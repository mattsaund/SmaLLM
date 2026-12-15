//! MiniCPM-V's encoder of images with its resampler (`resampler`), as
//! llama.cpp's `mtmd` runs it: MiniCPM-V 2.5 to 4.5 and MiniCPM-o 2.6, and
//! MiniCPM-OCR 1.0's (`minicpm_ocr_1_0`), whose pieces go through a merger of
//! 2 by 2 patches instead (a layer norm and a GELU network), in sides of
//! whole squares of them.
//!
//! MiniCPM-V 4.6's (`minicpmv4_6`) has that merger, and another within the
//! encoder, after the block the file names: each square of 2 by 2 patches
//! attends to itself, and its four rows side by side, normalized, go
//! through a GELU network (with tanh) and are added to their mean. The
//! blocks after it read a quarter of the rows, and the pieces are whole
//! squares of 4 by 4 patches.
//!
//! MiniCPM-V 4.7's (`minicpmv4_7`) is 4.6's, and its pieces are one piece of
//! media on a canvas (`Canvas` in `model/media.rs`): the whole image, then
//! the slices, with the rows of the markers between them, which the file
//! keeps (`v.tok_embd_sep`: `</image>`, `<slice>`, `</slice>` and a line
//! break). Its model places them on the canvas, and so does SmaLLM.
//! llama.cpp counts the markers on as text and goes on after the image from
//! fewer places than the model does.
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
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Canvas, Layout, Linear, Matrix, Media, Norm, hash_bytes};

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
    projection: Projection,
    /// The sides of the pieces are whole multiples of this: a patch, or a
    /// square of 2 by 2 of them for MiniCPM-OCR's merger.
    align: usize,
    /// MiniCPM-V 2.5's text around the slices rather than 2.6's, which also
    /// puts the image's number first.
    old_slices: bool,
    max_slices: usize,
    /// MiniCPM-V 4.6's merger within the encoder, where the file has one.
    inner: Option<Box<InnerMerger>>,
    /// MiniCPM-V 4.7's rows of `</image>`, `<slice>`, `</slice>` and a line
    /// break, one after another.
    separators: Option<Vec<f32>>,
}

/// MiniCPM-V 4.6's merger within the encoder, after block `after`: attention
/// within each square of 2 by 2 patches, then the square's rows side by
/// side, normalized, through a GELU network, plus their mean. The blocks
/// after it read a quarter of the rows.
struct InnerMerger {
    after: usize,
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    square_norm: Norm,
    up: Linear,
    down: Linear,
}

/// What makes the language model's rows of a piece's patches.
enum Projection {
    /// MiniCPM-V 2.5 to 4.5's resampler, boxed for its size.
    Resampler(Box<Resampler>),
    /// MiniCPM-OCR's: squares of 2 by 2 patches side by side, a layer norm
    /// and a GELU network (`mm.input_norm`, `mm.up`, `mm.down`).
    Merger {
        norm: Norm,
        up: Linear,
        down: Linear,
    },
}

/// The resampler: learned queries read the patches in one attention whose
/// keys carry 2D sine positions, then a norm and a map.
struct Resampler {
    /// The queries, already normalized.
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
        let ocr = settings.projector == "minicpm_ocr_1_0";
        let v47 = settings.projector == "minicpmv4_7";
        let v46 = settings.projector == "minicpmv4_6" || v47;
        let version = file.get_usize("clip.minicpmv_version").unwrap_or(2);
        if !ocr && !v46 && !matches!(version, 2..=6 | 100_045) {
            return Err(Error::unsupported(format!("MiniCPM-V's version {version}")));
        }
        let mut inner = None;
        let (projection, align) = match ocr || v46 {
            true => {
                // The merger at the end ("4x"), and for MiniCPM-V 4.6's
                // files of 16x the one within the encoder before it.
                let merge = file
                    .get_usize("clip.vision.projector.scale_factor")
                    .unwrap_or(4);
                match (merge, v46) {
                    (2, _) => {}
                    (4, true) => {
                        let merger = InnerMerger::bind(projector, width, settings.layers)?;
                        inner = Some(Box::new(merger));
                    }
                    _ => {
                        return Err(Error::unsupported(
                            "MiniCPM-OCR files that merge within the encoder",
                        ));
                    }
                }
                let merged = width * 4;
                let rows = |name: &str| -> Result<usize> {
                    file.tensor(name)
                        .map(|tensor| tensor.rows())
                        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
                };
                let hidden = rows("mm.up.weight")?;
                let output = rows("mm.down.weight")?;
                let projection = Projection::Merger {
                    norm: projector.norm("mm.input_norm", merged)?,
                    up: projector.linear("mm.up", hidden, merged)?,
                    down: projector.linear("mm.down", output, hidden)?,
                };
                // MiniCPM-V 4.6's pieces are whole squares of 4 by 4
                // patches, as its processor makes them, whichever merge.
                let squares = if v46 { 4 } else { 2 };
                (projection, common.patch_size * squares)
            }
            false => (
                Projection::Resampler(Box::new(Resampler::bind(projector, width, settings.eps)?)),
                common.patch_size,
            ),
        };
        let separators = match (v47, &projection) {
            (true, Projection::Merger { down, .. }) => {
                Some(projector.vector("v.tok_embd_sep", 4 * down.rows)?)
            }
            _ => None,
        };
        Ok(MiniCpmV {
            positions: positions.matrix,
            separators,
            projection,
            align,
            old_slices: !ocr && !v46 && version == 2,
            inner,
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
        match &self.projection {
            Projection::Resampler(resampler) => resampler.projection.rows,
            Projection::Merger { down, .. } => down.rows,
        }
    }

    /// The pieces of an image: the whole of it, then its slices where it
    /// covers more than one, with MiniCPM-V's text around them.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let (size, align) = (self.common.image_size, self.align);
        let (width, height) = (image.width(), image.height());
        let id = media_id(projector, image);
        let markup = |text: &str| Piece::Markup(text.to_string());
        let grid = sliced_grid(width, height, size, self.max_slices);
        let mut pieces = Vec::new();
        if !self.old_slices {
            pieces.push(Piece::ImageId);
        }
        let (overview_width, overview_height) =
            best_resize(width as f64, height as f64, size, align, grid.is_none());
        let overview = resize::resize(image, overview_width, overview_height, Filter::Bicubic);
        pieces.push(markup("<image>"));
        if let Some(separators) = &self.separators {
            let canvas = self.canvas(projector, image, &overview, grid, separators, id)?;
            pieces.push(Piece::Media(canvas));
            return Ok(pieces);
        }
        pieces.push(Piece::Media(self.piece(projector, &overview, id, 0)?));
        pieces.push(markup("</image>"));
        let Some((across, down)) = grid else {
            return Ok(pieces);
        };
        let (refined_width, refined_height) =
            refine_size(width, height, (across, down), size, align);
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

    /// MiniCPM-V 4.7's image as one piece of media on its canvas: the whole
    /// image's rows and `</image>`, then each slice's between `<slice>` and
    /// `</slice>`, line by line, with a line break after each line but the
    /// last, and a line break at the end, which the prompt keeps only where
    /// the text after the image starts with one.
    fn canvas(
        &self,
        projector: &Projector,
        image: &Image,
        overview: &Image,
        grid: Option<(usize, usize)>,
        separators: &[f32],
        id: u64,
    ) -> Result<Arc<Media>> {
        let out = self.width();
        let marker = |index: usize| &separators[index * out..(index + 1) * out];
        let (mut rows, whole) = self.piece_rows(projector, overview)?;
        rows.extend_from_slice(marker(0));
        let (mut slices, mut slice) = ((0, 0), (0, 0));
        if let Some((across, down)) = grid {
            let (size, align) = (self.common.image_size, self.align);
            let (refined_width, refined_height) =
                refine_size(image.width(), image.height(), (across, down), size, align);
            let refined = resize::resize(image, refined_width, refined_height, Filter::Bicubic);
            let (slice_width, slice_height) = (refined_width / across, refined_height / down);
            for y in 0..down {
                for x in 0..across {
                    let part = resize::crop(
                        &refined,
                        x * slice_width,
                        y * slice_height,
                        slice_width,
                        slice_height,
                    );
                    rows.extend_from_slice(marker(1));
                    let (part_rows, sides) = self.piece_rows(projector, &part)?;
                    rows.extend(part_rows);
                    rows.extend_from_slice(marker(2));
                    if x + 1 == across && y + 1 < down {
                        rows.extend_from_slice(marker(3));
                    }
                    slice = sides;
                }
            }
            slices = (across, down);
        }
        rows.extend_from_slice(marker(3));
        let canvas = Canvas {
            overview: whole,
            slices,
            slice,
            newline: true,
        };
        Ok(Arc::new(Media::new(rows, out, Layout::Canvas(canvas), id)?))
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
        let (rows, _) = self.piece_rows(projector, image)?;
        let id = hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
    }

    /// The rows of one piece of the image, and how many there are across
    /// and down where they make a grid (the mergers' squares).
    fn piece_rows(
        &self,
        projector: &Projector,
        image: &Image,
    ) -> Result<(Vec<f32>, (usize, usize))> {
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
        // The blocks, and MiniCPM-V 4.6's merger within them, which halves
        // the sides of the grid.
        let (mut columns, mut lines) = (across, down);
        match &self.inner {
            Some(merger) => {
                let blocks = self.vit.blocks.len();
                let first = Pass {
                    blocks: Some(0..merger.after + 1),
                    ..Pass::default()
                };
                self.vit.run(projector, &mut x, &first, |_, _| Ok(()))?;
                x = merger.run(projector, &x, (columns, lines), &self.vit);
                (columns, lines) = (columns / 2, lines / 2);
                let rest = Pass {
                    blocks: Some(merger.after + 1..blocks),
                    ..Pass::default()
                };
                self.vit.run(projector, &mut x, &rest, |_, _| Ok(()))?;
            }
            None => self
                .vit
                .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?,
        }
        let rows = match &self.projection {
            Projection::Resampler(resampler) => {
                resampler.run(projector, &x, d, columns, self.vit.eps)
            }
            Projection::Merger { norm, up, down } => {
                let merged = merge_patches(&x, d, columns, lines, 2);
                let cols = d * 4;
                let mut normed = vec![0.0f32; merged.len()];
                vit::layer_norm_rows(projector, &merged, norm, self.vit.eps, &mut normed);
                let count = merged.len() / cols;
                let mut hidden = vec![0.0f32; count * up.rows];
                vit::multiply(projector, &normed, cols, &mut [(up, &mut hidden)]);
                hidden
                    .iter_mut()
                    .for_each(|value| *value = super::whisper::gelu_exact(*value));
                let mut rows = vec![0.0f32; count * down.rows];
                vit::multiply(projector, &hidden, up.rows, &mut [(down, &mut rows)]);
                rows
            }
        };
        Ok((rows, (columns.div_ceil(2), lines.div_ceil(2))))
    }
}

impl InnerMerger {
    fn bind(projector: &Projector, width: usize, layers: usize) -> Result<InnerMerger> {
        let file = projector.gguf();
        let after = file
            .get_array("clip.vision.wa_layer_indexes")
            .and_then(|array| array.number(0))
            .map(|value| value as usize)
            .filter(|&after| after + 1 < layers)
            .ok_or_else(|| Error::format("the merger within the encoder has no place"))?;
        let name = |part: &str| format!("v.vit_merger.{part}");
        let hidden = file
            .tensor(&name("ds_ffn_up.weight"))
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: v.vit_merger.ds_ffn_up.weight"))?;
        Ok(InnerMerger {
            after,
            norm: projector.norm(&name("ln1"), width)?,
            q: projector.linear(&name("attn_q"), width, width)?,
            k: projector.linear(&name("attn_k"), width, width)?,
            v: projector.linear(&name("attn_v"), width, width)?,
            out: projector.linear(&name("attn_out"), width, width)?,
            square_norm: projector.norm(&name("ds_ln"), 4 * width)?,
            up: projector.linear(&name("ds_ffn_up"), hidden, 4 * width)?,
            down: projector.linear(&name("ds_ffn_down"), width, hidden)?,
        })
    }

    /// The rows of a grid of `across` by `down` patches merged into a
    /// quarter of them, a grid of half the sides, line by line.
    fn run(
        &self,
        projector: &Projector,
        x: &[f32],
        (across, down): (usize, usize),
        vit: &Vit,
    ) -> Vec<f32> {
        let (d, heads, head_dim, eps) = (vit.width, vit.heads, vit.head_dim, vit.eps);
        let n = across * down;
        let mut h = vec![0.0f32; n * d];
        vit::layer_norm_rows(projector, x, &self.norm, eps, &mut h);
        let (mut q, mut k, mut v) = (
            vec![0.0f32; n * d],
            vec![0.0f32; n * d],
            vec![0.0f32; n * d],
        );
        vit::multiply(
            projector,
            &h,
            d,
            &mut [(&self.q, &mut q), (&self.k, &mut k), (&self.v, &mut v)],
        );
        // Each row attends to the four of its square, a head at a time:
        // sixteen scores, too few to share among threads.
        let scale = 1.0 / (head_dim as f64).sqrt();
        for square in 0..n / 4 {
            let (line, column) = (square / (across / 2), square % (across / 2));
            let first = 2 * line * across + 2 * column;
            let rows = [first, first + 1, first + across, first + across + 1];
            for head in 0..heads {
                let at = |values: &[f32], row: usize| -> Vec<f64> {
                    values[row * d + head * head_dim..][..head_dim]
                        .iter()
                        .map(|&value| f64::from(value))
                        .collect()
                };
                let keys: Vec<Vec<f64>> = rows.iter().map(|&row| at(&k, row)).collect();
                let values: Vec<Vec<f64>> = rows.iter().map(|&row| at(&v, row)).collect();
                for &row in &rows {
                    let query = at(&q, row);
                    let mut scores: Vec<f64> = keys
                        .iter()
                        .map(|key| query.iter().zip(key).map(|(a, b)| a * b).sum::<f64>() * scale)
                        .collect();
                    let most = scores.iter().copied().fold(f64::MIN, f64::max);
                    scores
                        .iter_mut()
                        .for_each(|score| *score = (*score - most).exp());
                    let total: f64 = scores.iter().sum();
                    let out = &mut h[row * d + head * head_dim..][..head_dim];
                    for (i, value) in out.iter_mut().enumerate() {
                        let mixed: f64 = scores.iter().zip(&values).map(|(s, v)| s * v[i]).sum();
                        *value = (mixed / total) as f32;
                    }
                }
            }
        }
        let mut attended = vec![0.0f32; n * d];
        vit::multiply(projector, &h, d, &mut [(&self.out, &mut attended)]);
        drop((h, q, k, v));
        vit::add(&mut attended, x);
        // Each square's four rows side by side, normalized, through the
        // network (GELU with tanh), plus their mean.
        let merged = merge_patches(&attended, d, across, down, 2);
        drop(attended);
        let count = n / 4;
        let mut normed = vec![0.0f32; merged.len()];
        vit::layer_norm_rows(projector, &merged, &self.square_norm, eps, &mut normed);
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &normed, 4 * d, &mut [(&self.up, &mut hidden)]);
        drop(normed);
        let ones = vec![1.0f32; self.up.rows];
        for row in hidden.chunks_mut(self.up.rows) {
            projector.kernels().gelu_mul(row, &ones);
        }
        let mut out = vec![0.0f32; count * d];
        vit::multiply(
            projector,
            &hidden,
            self.up.rows,
            &mut [(&self.down, &mut out)],
        );
        for (row, square) in out.chunks_mut(d).zip(merged.chunks(4 * d)) {
            for (c, value) in row.iter_mut().enumerate() {
                let sum = square[c] + square[d + c] + square[2 * d + c] + square[3 * d + c];
                *value += sum * 0.25;
            }
        }
        out
    }
}

impl Resampler {
    fn bind(projector: &Projector, width: usize, eps: f32) -> Result<Resampler> {
        let file = projector.gguf();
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
        vit::layer_norm_rows(projector, &raw, &query_norm, eps, &mut queries);
        // In single precision, as llama.cpp fills them in.
        let quarter = output / 4;
        let omega = (0..quarter)
            .map(|i| 1.0 / 10_000f32.powf(i as f32 / quarter as f32))
            .collect();
        let linear = |name: &str, rows: usize, cols: usize| projector.linear(name, rows, cols);
        Ok(Resampler {
            queries,
            kv: linear("resampler.kv", output, width)?,
            kv_norm: projector.norm("resampler.ln_kv", output)?,
            q: linear("resampler.attn.q", output, output)?,
            k: linear("resampler.attn.k", output, output)?,
            v: linear("resampler.attn.v", output, output)?,
            out: linear("resampler.attn.out", output, output)?,
            post_norm: projector.norm("resampler.ln_post", output)?,
            projection: linear("resampler.proj", output, output)?,
            omega,
        })
    }

    /// The rows of the patches `x`, rows of `d`, `across` a line.
    fn run(&self, projector: &Projector, x: &[f32], d: usize, across: usize, eps: f32) -> Vec<f32> {
        let n = x.len() / d;
        let out_width = self.projection.rows;
        let mut mapped = vec![0.0f32; n * out_width];
        vit::multiply(projector, x, d, &mut [(&self.kv, &mut mapped)]);
        let mut values = vec![0.0f32; mapped.len()];
        vit::layer_norm_rows(projector, &mapped, &self.kv_norm, eps, &mut values);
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
        vit::layer_norm_rows(projector, &outs, &self.post_norm, eps, &mut normed);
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
pub(crate) fn ensure_divide(length: f64, align: usize) -> usize {
    ((length / align as f64).round_ties_even() as usize * align).max(align)
}

/// The size of about `size` by `size` pixels with the shape of `width` by
/// `height`, in whole multiples of `align`, as MiniCPM-V's processor's
/// `find_best_resize` computes it in double precision. A smaller image
/// keeps its size unless `upscale` is set.
pub(crate) fn best_resize(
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
pub(crate) fn sliced_grid(
    width: usize,
    height: usize,
    size: usize,
    most: usize,
) -> Option<(usize, usize)> {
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
pub(crate) fn refine_size(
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
