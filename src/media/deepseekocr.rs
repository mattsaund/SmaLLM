//! DeepSeek-OCR's encoders of images (`deepseekocr`, `deepseekocr2`), as
//! DeepSeek's own code runs them.
//!
//! An image is read whole, fitted into a square of 1,024 pixels and padded
//! with gray. When a side is longer than 640 pixels it is also read in
//! tiles of 640, two to nine of them, in the grid whose shape is nearest
//! the image's. Each square goes through two encoders in turn.
//!
//! SAM's ViT-B cuts it into patches of 16 pixels with learned positions and
//! runs twelve blocks. Eight of them attend within windows of 14 by 14
//! patches and four see the whole square. Each adds positions relative to
//! the query, by line and by column, to the scores. Convolutions then
//! shrink the patches to a fourth on each side, 1,024 channels deep.
//!
//! Those places stand in for the patches of a CLIP ViT-L, which puts its
//! class row first, adds its positions and runs its 24 blocks. Each CLIP
//! row but the class row, beside the SAM place it came from, is mapped to
//! the language model's width.
//!
//! The tiles come first, a line of patches across the whole grid at a time,
//! each line ending in a learned newline row. The whole image follows the
//! same way, and a learned separator ends it. No text goes around them.
//!
//! DeepSeek-OCR 2's (`deepseekocr2`) has the same SAM, with tiles of 768
//! pixels, two to six of them. A Qwen2 of 24 blocks reads SAM's places in
//! its stead: as many learned queries follow them, the places attend to
//! each other and each query to the places and the queries up to itself,
//! and only the queries come out, to be mapped. Its tiles' rows follow each
//! other without newlines.
//!
//! llama.cpp departs from DeepSeek's code in four ways, and this follows
//! DeepSeek's. The tables of positions are resized for the tiles with
//! Pillow's smoothing, as `F.interpolate(antialias=True)` resizes them.
//! CLIP's class row keeps the first position, where llama.cpp gives it the
//! last once the table is resized. SAM's GELU is exact. The whole image is
//! fitted and centered as Pillow's `ImageOps.pad` does it, with halves
//! rounded to even. DeepSeek's code computes in bfloat16, and this in single
//! precision.
//!
//! The rows meet the Q8_0 maps as floats ([`vit::multiply_floats`]), where
//! the other encoders round them to 8 bits first, as llama.cpp does. SAM's
//! rows lose too much that way: a few of a photo's end under 0.7 from what
//! DeepSeek's code computes in double precision. As floats they match it to
//! 1.000000, for 40 percent more time.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The side of the whole image in pixels, in DeepSeek's mode for documents
/// ("Gundam"). Its tiles are 640 pixels, or 768 for DeepSeek-OCR 2.
const BASE: usize = 1024;

/// The fewest tiles.
const MIN_TILES: usize = 2;

/// SAM's patches are 16 pixels a side.
const SAM_PATCH: usize = 16;

/// The most patches on a side of a square SAM reads.
const MAX_SIDE: usize = BASE / SAM_PATCH;

/// The blocks of SAM that see the whole square.
const GLOBAL: [usize; 4] = [2, 5, 8, 11];

/// The epsilons of SAM's norms and of CLIP's.
const SAM_EPS: f32 = 1e-6;
const CLIP_EPS: f32 = 1e-5;

/// The gray around the whole image: the mean, a half, of 255, truncated.
const GRAY: [u8; 3] = [127, 127, 127];

/// Rows that SAM's network takes at once, so that its middle stays small.
const NETWORK_ROWS: usize = 1024;

/// Floats of patches that a convolution gathers at once.
const PATCH_FLOATS: usize = 1 << 21;

/// One of SAM's blocks.
struct SamBlock {
    norm1: Norm,
    /// The queries, keys and values, parts of one map.
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    /// Positions relative to the query, by line and by column: a head's
    /// width of floats for each distance, from the most negative.
    rel_h: Vec<f32>,
    rel_w: Vec<f32>,
    norm2: Norm,
    up: Linear,
    down: Linear,
}

/// A convolution: the kernel of each output as a row of the matrix, each
/// input channel's square in turn, line by line.
struct Conv {
    kernels: Linear,
    size: usize,
    inputs: usize,
}

impl Conv {
    fn bind(projector: &Projector, name: &str, size: usize) -> Result<Conv> {
        let outputs = projector
            .gguf()
            .tensor(name)
            .and_then(|tensor| tensor.dims.last().copied())
            .ok_or_else(|| Error::format(format!("the encoder has no {name}")))?;
        let kernels = vit::matrix_of(projector, name, outputs)?;
        let inputs = kernels.matrix.cols / (size * size);
        if inputs == 0 || inputs * size * size != kernels.matrix.cols {
            return Err(Error::format(format!(
                "{name} is not a {size} by {size} kernel"
            )));
        }
        Ok(Conv {
            kernels,
            size,
            inputs,
        })
    }
}

/// SAM's ViT-B and the convolutions after it.
struct Sam {
    patches: PatchEmbedding,
    /// The learned positions, `side` by `side` places, in the file.
    positions: Linear,
    side: usize,
    width: usize,
    heads: usize,
    /// The side of the windows of the blocks that do not see the whole
    /// square.
    window: usize,
    blocks: Vec<SamBlock>,
    /// The neck: a map to fewer channels, a norm, a convolution of 3 by 3,
    /// and a norm.
    neck_map: Linear,
    neck_norm1: Norm,
    neck_conv: Conv,
    neck_norm2: Norm,
    /// Two convolutions of 3 by 3 with a step of two, which halve the sides.
    shrink: [Conv; 2],
}

impl Sam {
    fn bind(projector: &Projector) -> Result<Sam> {
        let file = projector.gguf();
        let number = |key: &str| {
            file.get_usize(key)
                .filter(|&value| value > 0 && value <= 1 << 16)
                .ok_or_else(|| Error::format(format!("{key} is missing or out of range")))
        };
        let layers = number("clip.vision.sam.block_count")?;
        let width = number("clip.vision.sam.embedding_length")?;
        let heads = number("clip.vision.sam.head_count")?;
        let window = number("clip.vision.window_size")?;
        if width % heads != 0 || window > MAX_SIDE || GLOBAL.iter().any(|&b| b >= layers) {
            return Err(Error::format("SAM's settings do not fit together"));
        }
        let head_dim = width / heads;
        let patches = PatchEmbedding::bind_named(projector, "v.sam.patch_embd", width, SAM_PATCH)?;
        let count = file
            .tensor("v.sam.pos_embd.weight")
            .map(|tensor| tensor.n_elements() / width)
            .ok_or_else(|| Error::format("missing tensor: v.sam.pos_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side * side != count || side == 0 {
            return Err(Error::format("SAM's positions are not a square"));
        }
        let positions = vit::matrix_of(projector, "v.sam.pos_embd.weight", count)?;
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            let name = |part: &str| format!("v.sam.blk.{index}.{part}");
            let qkv = projector.linear(&name("attn.qkv"), 3 * width, width)?;
            let relative = |part: &str| -> Result<Vec<f32>> {
                let part = name(part);
                let len = file.tensor(&part).map_or(0, |tensor| tensor.n_elements());
                if len == 0 || len % head_dim != 0 {
                    return Err(Error::format(format!(
                        "{part} is missing or of another width"
                    )));
                }
                projector.vector(&part, len)
            };
            let n_ff = file
                .tensor(&name("mlp.lin1.weight"))
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {}", name("mlp.lin1"))))?;
            blocks.push(SamBlock {
                norm1: projector.norm(&name("pre_ln"), width)?,
                q: qkv.part(0, width),
                k: qkv.part(width, width),
                v: qkv.part(2 * width, width),
                out: projector.linear(&name("attn.out"), width, width)?,
                rel_h: relative("attn.pos_h.weight")?,
                rel_w: relative("attn.pos_w.weight")?,
                norm2: projector.norm(&name("post_ln"), width)?,
                up: projector.linear(&name("mlp.lin1"), n_ff, width)?,
                down: projector.linear(&name("mlp.lin2"), width, n_ff)?,
            });
        }
        let neck = Conv::bind(projector, "v.sam.neck.0.weight", 1)?;
        let channels = neck.kernels.rows;
        let neck_conv = Conv::bind(projector, "v.sam.neck.2.weight", 3)?;
        let shrink = [
            Conv::bind(projector, "v.sam.net_2.weight", 3)?,
            Conv::bind(projector, "v.sam.net_3.weight", 3)?,
        ];
        let chained = neck.inputs == width
            && neck_conv.inputs == channels
            && neck_conv.kernels.rows == channels
            && shrink[0].inputs == channels
            && shrink[1].inputs == shrink[0].kernels.rows;
        if !chained {
            return Err(Error::format("SAM's convolutions do not chain"));
        }
        Ok(Sam {
            patches,
            positions,
            side,
            width,
            heads,
            window,
            blocks,
            neck_map: neck.kernels,
            neck_norm1: projector.norm("v.sam.neck.1", channels)?,
            neck_conv,
            neck_norm2: projector.norm("v.sam.neck.3", channels)?,
            shrink,
        })
    }

    /// The channels of each place it puts out.
    fn output(&self) -> usize {
        self.shrink[1].kernels.rows
    }

    /// The places of a square of `size` pixels, given as planes: a fourth of
    /// its patches on each side, line by line. Returns them and their side.
    fn run(&self, projector: &Projector, planes: &[f32], size: usize) -> (Vec<f32>, usize) {
        let grid = size / SAM_PATCH;
        let d = self.width;
        let mut x = self.patches.apply(projector, planes, size, size);
        // The table of positions, resized to the square where it differs.
        let mut table = vec![0.0f32; self.side * self.side * d];
        let map = projector.gguf().mapping();
        for (index, row) in table.chunks_mut(d).enumerate() {
            read_row(map, &self.positions.matrix, index, row);
        }
        if grid != self.side {
            let sides = (self.side, self.side);
            table = resize::resize_floats(&table, sides, d, (grid, grid), Filter::Bicubic);
        }
        vit::add(&mut x, &table);
        drop(table);
        for (index, block) in self.blocks.iter().enumerate() {
            self.block(projector, block, &mut x, grid, GLOBAL.contains(&index));
        }
        // The neck, and the two convolutions that shrink the sides.
        let channels = self.neck_map.rows;
        let mut y = vec![0.0f32; grid * grid * channels];
        vit::multiply(projector, &x, d, &mut [(&self.neck_map, &mut y)]);
        drop(x);
        let mut normed = vec![0.0f32; y.len()];
        vit::layer_norm_rows(projector, &y, &self.neck_norm1, SAM_EPS, &mut normed);
        let (y, _) = convolve(projector, &normed, grid, &self.neck_conv, 1, 1);
        vit::layer_norm_rows(projector, &y, &self.neck_norm2, SAM_EPS, &mut normed);
        let (y, half) = convolve(projector, &normed, grid, &self.shrink[0], 2, 1);
        convolve(projector, &y, half, &self.shrink[1], 2, 1)
    }

    /// One block over the rows of a square of `grid` by `grid` patches, in
    /// place: the whole square attended at once where `whole` is set, and
    /// its windows otherwise.
    fn block(
        &self,
        projector: &Projector,
        block: &SamBlock,
        x: &mut [f32],
        grid: usize,
        whole: bool,
    ) {
        let d = self.width;
        let mut h = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, x, &block.norm1, SAM_EPS, &mut h);
        // The rows attention reads: the square's, or each window's together,
        // with zeros past the edge, as SAM pads the square to whole windows.
        let side = if whole { grid } else { self.window };
        let rows = match whole {
            true => h,
            false => partition(&h, grid, side, d),
        };
        let count = rows.len() / d;
        let area = side * side;
        let windows: Vec<Range<usize>> = (0..count / area)
            .map(|window| window * area..(window + 1) * area)
            .collect();
        let (mut q, mut k, mut v) = (
            vec![0.0f32; count * d],
            vec![0.0f32; count * d],
            vec![0.0f32; count * d],
        );
        vit::multiply_floats(
            projector,
            &rows,
            d,
            &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
        );
        drop(rows);
        let head_dim = d / self.heads;
        let rel_h = relative_table(&block.rel_h, head_dim, 2 * side - 1);
        let rel_w = relative_table(&block.rel_w, head_dim, 2 * side - 1);
        // Each score gains the query's product with the position of the
        // key's line relative to its own, and of the key's column.
        let bias = |head: usize, window: usize, row: usize, scores: &mut [f32]| {
            let place = row - windows[window].start;
            let (line, column) = (place / side, place % side);
            let query = &q[row * d + head * head_dim..][..head_dim];
            let dot = |table: &[f32], distance: usize| -> f32 {
                let position = &table[distance * head_dim..][..head_dim];
                query.iter().zip(position).map(|(a, b)| a * b).sum()
            };
            let (mut by_line, mut by_column) = ([0.0f32; MAX_SIDE], [0.0f32; MAX_SIDE]);
            for key in 0..side {
                by_line[key] = dot(&rel_h, line + side - 1 - key);
                by_column[key] = dot(&rel_w, column + side - 1 - key);
            }
            for (key, score) in scores.iter_mut().enumerate() {
                *score += by_line[key / side] + by_column[key % side];
            }
        };
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; count * d];
        vit::attend_biased(
            projector,
            &q,
            &k,
            &v,
            self.heads,
            &windows,
            scale,
            Some(&bias),
            &mut attended,
        );
        drop((q, k, v));
        let attended = match whole {
            true => attended,
            false => unpartition(&attended, grid, side, d),
        };
        let mut out = vec![0.0f32; x.len()];
        vit::multiply_floats(projector, &attended, d, &mut [(&block.out, &mut out)]);
        vit::add(x, &out);
        drop((attended, out));
        // The network, a few rows at a time.
        let n_ff = block.up.rows;
        let rows = NETWORK_ROWS.min(x.len() / d);
        let (mut normed, mut middle, mut out) = (
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * n_ff],
            vec![0.0f32; rows * d],
        );
        for chunk in x.chunks_mut(rows * d) {
            let count = chunk.len() / d;
            let normed = &mut normed[..count * d];
            let (middle, out) = (&mut middle[..count * n_ff], &mut out[..count * d]);
            vit::layer_norm_rows(projector, chunk, &block.norm2, SAM_EPS, normed);
            vit::multiply_floats(projector, normed, d, &mut [(&block.up, &mut *middle)]);
            gelu(projector, middle, n_ff);
            vit::multiply_floats(projector, middle, n_ff, &mut [(&block.down, &mut *out)]);
            vit::add(chunk, out);
        }
    }
}

/// The exact GELU of every value of `x`, rows of `width` shared among the
/// threads.
fn gelu(projector: &Projector, x: &mut [f32], width: usize) {
    let at = super::SharedOut(x.as_mut_ptr());
    projector
        .pool()
        .ranges(x.len() / width, 16, &|rows: Range<usize>| {
            for row in rows {
                // SAFETY: each row is taken by one thread, inside `x`.
                let values = unsafe { at.slice(row * width, width) };
                values
                    .iter_mut()
                    .for_each(|value| *value = super::whisper::gelu_exact(*value));
            }
        });
}

/// The rows of a square of `grid` by `grid` places, rows of `d`, window by
/// window: each window's `side` by `side` places together, line by line,
/// and zeros for the places past the edge.
fn partition(x: &[f32], grid: usize, side: usize, d: usize) -> Vec<f32> {
    let across = grid.div_ceil(side);
    let mut out = vec![0.0f32; across * across * side * side * d];
    for (window, rows) in out.chunks_mut(side * side * d).enumerate() {
        let (top, left) = (window / across * side, window % across * side);
        for line in 0..side.min(grid.saturating_sub(top)) {
            let count = side.min(grid - left);
            let from = ((top + line) * grid + left) * d;
            rows[line * side * d..][..count * d].copy_from_slice(&x[from..from + count * d]);
        }
    }
    out
}

/// The rows of [`partition`]'s windows put back in the square's order,
/// without those past the edge.
fn unpartition(x: &[f32], grid: usize, side: usize, d: usize) -> Vec<f32> {
    let across = grid.div_ceil(side);
    let mut out = vec![0.0f32; grid * grid * d];
    for (window, rows) in x.chunks(side * side * d).enumerate() {
        let (top, left) = (window / across * side, window % across * side);
        for line in 0..side.min(grid.saturating_sub(top)) {
            let count = side.min(grid - left);
            let to = ((top + line) * grid + left) * d;
            out[to..to + count * d].copy_from_slice(&rows[line * side * d..][..count * d]);
        }
    }
    out
}

/// A table of positions relative to the query, `head_dim` floats for each
/// distance, resized to `len` distances where it has another number, as
/// SAM resizes it: `F.interpolate(mode="linear")`, the corners not aligned.
fn relative_table(table: &[f32], head_dim: usize, len: usize) -> Cow<'_, [f32]> {
    let have = table.len() / head_dim;
    if have == len {
        return Cow::Borrowed(table);
    }
    let scale = have as f64 / len as f64;
    let mut out = vec![0.0f32; len * head_dim];
    for (index, row) in out.chunks_mut(head_dim).enumerate() {
        let source = ((index as f64 + 0.5) * scale - 0.5).max(0.0);
        let first = (source as usize).min(have - 1);
        let next = (first + 1).min(have - 1);
        let weight = (source - first as f64).clamp(0.0, 1.0) as f32;
        let (a, b) = (&table[first * head_dim..], &table[next * head_dim..]);
        for (i, value) in row.iter_mut().enumerate() {
            *value = a[i] * (1.0 - weight) + b[i] * weight;
        }
    }
    Cow::Owned(out)
}

/// A convolution of `conv.size` by `conv.size` over every channel of `x`,
/// `side` by `side` places of `conv.inputs` channels each, with `pad` zeros
/// around it and a step of `stride`, as PyTorch's `Conv2d` computes it. The
/// patches are gathered a band of lines at a time, so they stay small.
/// Returns the places out and their side.
fn convolve(
    projector: &Projector,
    x: &[f32],
    side: usize,
    conv: &Conv,
    stride: usize,
    pad: usize,
) -> (Vec<f32>, usize) {
    let (k, inputs, outputs) = (conv.size, conv.inputs, conv.kernels.rows);
    let out_side = (side + 2 * pad - k) / stride + 1;
    let cols = inputs * k * k;
    let band = (PATCH_FLOATS / (out_side * cols)).clamp(1, out_side);
    let mut out = vec![0.0f32; out_side * out_side * outputs];
    let mut patches = Vec::new();
    for first in (0..out_side).step_by(band) {
        let lines = band.min(out_side - first);
        patches.clear();
        patches.resize(lines * out_side * cols, 0.0);
        for (index, patch) in patches.chunks_mut(cols).enumerate() {
            let (oy, ox) = (first + index / out_side, index % out_side);
            for ky in 0..k {
                let y = (oy * stride + ky).wrapping_sub(pad);
                if y >= side {
                    continue;
                }
                for kx in 0..k {
                    let column = (ox * stride + kx).wrapping_sub(pad);
                    if column >= side {
                        continue;
                    }
                    let place = &x[(y * side + column) * inputs..][..inputs];
                    for (channel, &value) in place.iter().enumerate() {
                        patch[(channel * k + ky) * k + kx] = value;
                    }
                }
            }
        }
        let rows = &mut out[first * out_side * outputs..(first + lines) * out_side * outputs];
        vit::multiply(projector, &patches, cols, &mut [(&conv.kernels, rows)]);
    }
    (out, out_side)
}

/// The grid of tiles for an image of `width` by `height`, tiles across and
/// down, as DeepSeek's `dynamic_preprocess` picks it. Of the grids of two to
/// nine tiles, fewer tiles first, it takes the one whose shape is nearest
/// the image's. Of two as near, it takes the larger where the image covers
/// more than half of it. In double precision, as Python computes it.
fn tile_grid(width: usize, height: usize, tile: usize, max_tiles: usize) -> (usize, usize) {
    let mut grids = Vec::new();
    for n in MIN_TILES..=max_tiles {
        for across in 1..=n {
            for down in 1..=n {
                let fits = (MIN_TILES..=max_tiles).contains(&(across * down));
                if fits && !grids.contains(&(across, down)) {
                    grids.push((across, down));
                }
            }
        }
    }
    grids.sort_by_key(|&(across, down)| across * down);
    let aspect = width as f64 / height as f64;
    let area = (width * height) as f64;
    let (mut best, mut nearest) = ((1, 1), f64::INFINITY);
    for (across, down) in grids {
        let distance = (aspect - across as f64 / down as f64).abs();
        if distance < nearest {
            (best, nearest) = ((across, down), distance);
        } else if distance == nearest && area > 0.5 * (tile * tile * across * down) as f64 {
            best = (across, down);
        }
    }
    best
}

/// What reads SAM's places after it.
enum Second {
    /// DeepSeek-OCR's CLIP ViT-L: its class row first, its learned
    /// positions (the class row's, then a square of `side` by `side`), and
    /// each of its rows mapped beside the SAM place it came from. Each line
    /// of patches ends in a learned newline row.
    Clip {
        vit: Vit,
        class: Vec<f32>,
        positions: Linear,
        side: usize,
        newline: Vec<f32>,
    },
    /// DeepSeek-OCR 2's Qwen2: as many learned queries as SAM has places
    /// follow them, and only the queries come out. The places see each
    /// other, and each query sees the places and the queries up to itself.
    Qwen2 {
        vit: Vit,
        /// The queries for each number of places, in the file.
        queries: Vec<Linear>,
    },
}

/// The base of the rotary angles of DeepSeek-OCR 2's Qwen2.
const QWEN2_ROPE_BASE: f64 = 1_000_000.0;

/// DeepSeek-OCR's encoder of images, and DeepSeek-OCR 2's.
pub(crate) struct DeepseekOcr {
    common: Common,
    sam: Sam,
    second: Second,
    projection: Linear,
    separator: Vec<f32>,
    /// The side of a tile, and the most tiles: 640 and nine for DeepSeek-OCR,
    /// 768 and six for DeepSeek-OCR 2.
    tile: usize,
    max_tiles: usize,
}

impl DeepseekOcr {
    pub fn bind(projector: &Projector) -> Result<DeepseekOcr> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let sam = Sam::bind(projector)?;
        if sam.output() != width {
            return Err(Error::format(
                "SAM's places are not as wide as the rows after it",
            ));
        }
        let second = match settings.projector.as_str() {
            "deepseekocr2" => {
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
                vit.float_rows = true;
                if vit.head_dim % 2 != 0 {
                    return Err(Error::format("a head is not whole pairs"));
                }
                let mut queries = Vec::new();
                for size in [768, 1024] {
                    let name = format!("v.resample_query_{size}.weight");
                    let count = file
                        .tensor(&name)
                        .map(|tensor| tensor.n_elements() / width)
                        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
                    queries.push(vit::matrix_of(projector, &name, count)?);
                }
                Second::Qwen2 { vit, queries }
            }
            _ => {
                // CLIP's norms take 1e-5, though the file gives SAM's 1e-6.
                let mut vit = Vit::bind(
                    projector,
                    settings.layers,
                    width,
                    settings.n_ff,
                    settings.heads,
                    CLIP_EPS,
                    Activation::GeluQuick,
                )?;
                vit.float_rows = true;
                let count = file
                    .tensor("v.position_embd.weight")
                    .map(|tensor| tensor.n_elements() / width)
                    .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
                let side = (count.saturating_sub(1) as f64).sqrt() as usize;
                if side == 0 || side * side + 1 != count {
                    return Err(Error::format(
                        "CLIP's positions are not a square and a class row",
                    ));
                }
                let output = file
                    .tensor("mm.model.fc.weight")
                    .map(|tensor| tensor.rows())
                    .unwrap_or(0);
                Second::Clip {
                    vit,
                    class: projector.vector("v.class_embd", width)?,
                    positions: vit::matrix_of(projector, "v.position_embd.weight", count)?,
                    side,
                    newline: projector.vector("v.image_newline", output)?,
                }
            }
        };
        let (output, inputs) = file
            .tensor("mm.model.fc.weight")
            .map(|tensor| (tensor.rows(), tensor.cols()))
            .ok_or_else(|| Error::format("missing tensor: mm.model.fc.weight"))?;
        // CLIP's rows go into the map beside SAM's places, Qwen2's alone.
        let expected = match second {
            Second::Clip { .. } => 2 * width,
            Second::Qwen2 { .. } => width,
        };
        if inputs != expected {
            return Err(Error::format("the projector reads rows of another width"));
        }
        let (tile, max_tiles) = match second {
            Second::Clip { .. } => (640, 9),
            Second::Qwen2 { .. } => (768, 6),
        };
        Ok(DeepseekOcr {
            common,
            sam,
            second,
            projection: projector.linear("mm.model.fc", output, inputs)?,
            separator: projector.vector("v.view_seperator", output)?,
            tile,
            max_tiles,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The pieces of an image, as llama.cpp hands them to the model: the
    /// tiles where it is larger than one, DeepSeek-OCR's a line of them in
    /// each piece and DeepSeek-OCR 2's one in each, and then the whole image
    /// with the separator.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let (width, height) = (image.width(), image.height());
        let d = self.projection.rows;
        let id = media_id(projector, image);
        let piece = |rows: Vec<f32>, index: usize| -> Result<Piece> {
            let id = crate::model::hash_bytes(
                &[id.to_le_bytes(), (index as u64).to_le_bytes()].concat(),
            );
            Ok(Piece::Media(Arc::new(Media::new(
                rows,
                d,
                Layout::Line,
                id,
            )?)))
        };
        let tile = self.tile;
        let mut pieces = Vec::new();
        if width > tile || height > tile {
            let (across, down) = tile_grid(width, height, tile, self.max_tiles);
            let resized = resize::resize(image, tile * across, tile * down, Filter::Bicubic);
            for tile_line in 0..down {
                let tiles: Vec<(Vec<f32>, usize)> = (0..across)
                    .map(|column| {
                        let (x, y) = (column * tile, tile_line * tile);
                        self.view(projector, &resize::crop(&resized, x, y, tile, tile))
                    })
                    .collect();
                match &self.second {
                    // A line of patches across every tile, then the newline.
                    Second::Clip { newline, .. } => {
                        let side = tiles[0].1;
                        let mut rows = Vec::with_capacity((across * side + 1) * side * d);
                        for line in 0..side {
                            for (tile, _) in &tiles {
                                rows.extend_from_slice(
                                    &tile[line * side * d..(line + 1) * side * d],
                                );
                            }
                            rows.extend_from_slice(newline);
                        }
                        pieces.push(piece(rows, 1 + tile_line)?);
                    }
                    Second::Qwen2 { .. } => {
                        for (column, (rows, _)) in tiles.into_iter().enumerate() {
                            pieces.push(piece(rows, 1 + tile_line * across + column)?);
                        }
                    }
                }
            }
        }
        let whole = resize::pillow_pad(image, BASE, BASE, Filter::Bicubic, GRAY);
        let (overview, side) = self.view(projector, &whole);
        let mut rows = Vec::with_capacity(overview.len() + (side + 1) * d);
        match &self.second {
            Second::Clip { newline, .. } => {
                for line in overview.chunks(side * d) {
                    rows.extend_from_slice(line);
                    rows.extend_from_slice(newline);
                }
            }
            Second::Qwen2 { .. } => rows.extend_from_slice(&overview),
        }
        rows.extend_from_slice(&self.separator);
        pieces.push(piece(rows, 0)?);
        Ok(pieces)
    }

    /// The rows of one square, the whole image or a tile: SAM, then what
    /// reads its places, then the map. Returns them and the side of SAM's
    /// places.
    fn view(&self, projector: &Projector, square: &Image) -> (Vec<f32>, usize) {
        let planes = resize::normalize(square, self.common.mean, self.common.std);
        let (places, side) = self.sam.run(projector, &planes, square.width());
        drop(planes);
        let n = side * side;
        let joined = match &self.second {
            Second::Clip {
                vit,
                class,
                positions,
                side: table_side,
                ..
            } => {
                // CLIP's rows: the class row first, then SAM's places, each
                // with its position.
                let d = vit.width;
                let mut x = vec![0.0f32; (n + 1) * d];
                x[..d].copy_from_slice(class);
                x[d..].copy_from_slice(&places);
                let table = clip_positions(projector, positions, *table_side, d, side);
                vit::add(&mut x, &table);
                vit.run(projector, &mut x, &Pass::default(), |_, _| Ok(()))
                    .expect("nothing is tapped");
                // Each CLIP row but the class row, beside the SAM place it
                // came from.
                let mut joined = vec![0.0f32; n * 2 * d];
                for (index, row) in joined.chunks_mut(2 * d).enumerate() {
                    row[..d].copy_from_slice(&x[(index + 1) * d..(index + 2) * d]);
                    row[d..].copy_from_slice(&places[index * d..(index + 1) * d]);
                }
                joined
            }
            Second::Qwen2 { vit, queries } => {
                let d = vit.width;
                let mut x = places;
                // The queries for this many places: a file without them
                // reads none, and the map gets no rows.
                let Some(table) = queries.iter().find(|table| table.rows == n) else {
                    return (Vec::new(), side);
                };
                let map = projector.gguf().mapping();
                let mut row = vec![0.0f32; d];
                for index in 0..n {
                    read_row(map, &table.matrix, index, &mut row);
                    x.extend_from_slice(&row);
                }
                let rope = line_angles(2 * n, vit.head_dim, QWEN2_ROPE_BASE);
                // The places see each other, and each query the places and
                // the queries up to itself.
                let mask = |_: usize, _: usize, row: usize, scores: &mut [f32]| {
                    let from = if row < n { n } else { row + 1 };
                    scores[from..].fill(f32::NEG_INFINITY);
                };
                let pass = Pass {
                    rope: Some(&rope),
                    rope_parts: 1,
                    bias: Some(&mask),
                    ..Pass::default()
                };
                vit.run(projector, &mut x, &pass, |_, _| Ok(()))
                    .expect("nothing is tapped");
                x.split_off(n * d)
            }
        };
        let cols = self.projection.matrix.cols;
        let count = joined.len() / cols;
        let mut rows = vec![0.0f32; count * self.projection.rows];
        vit::multiply_floats(
            projector,
            &joined,
            cols,
            &mut [(&self.projection, &mut rows)],
        );
        (rows, side)
    }
}

/// CLIP's positions for a square of `side` by `side` places: the class row's
/// first, then the patches', resized from the table's square of
/// `table_side` where it has another side.
fn clip_positions(
    projector: &Projector,
    positions: &Linear,
    table_side: usize,
    d: usize,
    side: usize,
) -> Vec<f32> {
    let mut table = vec![0.0f32; positions.rows * d];
    let map = projector.gguf().mapping();
    for (index, row) in table.chunks_mut(d).enumerate() {
        read_row(map, &positions.matrix, index, row);
    }
    if side == table_side {
        return table;
    }
    let sides = (table_side, table_side);
    let patches = resize::resize_floats(&table[d..], sides, d, (side, side), Filter::Bicubic);
    table.truncate(d);
    table.extend_from_slice(&patches);
    table
}

/// The rotary angles of rows `0..count` of a line, as Qwen2 turns them
/// (NEOX's layout, over the whole head): a `(cos, sin)` pair for each of a
/// head's pairs, in each row. In double precision, then rounded.
fn line_angles(count: usize, head_dim: usize, base: f64) -> Vec<f32> {
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(count * head_dim);
    for position in 0..count {
        for pair in 0..half {
            let frequency = base.powf(-((2 * pair) as f64) / head_dim as f64);
            let angle = position as f64 * frequency;
            out.extend([angle.cos() as f32, angle.sin() as f32]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_are_picked_as_deepseek_picks_them() {
        // From DeepSeek's `dynamic_preprocess`, run on these sizes. 1920 by
        // 1080 is as near 2 by 1 as 4 by 2, and covers more than half of
        // the larger.
        let cases = [
            ((1000, 667), (3, 2)),
            ((800, 1200), (2, 3)),
            ((1920, 1080), (4, 2)),
            ((2000, 500), (4, 1)),
            ((641, 641), (2, 2)),
            ((700, 3000), (1, 4)),
            ((1280, 1280), (2, 2)),
            ((3000, 1000), (3, 1)),
        ];
        for ((width, height), expected) in cases {
            assert_eq!(
                tile_grid(width, height, 640, 9),
                expected,
                "{width} by {height}"
            );
        }
    }

    #[test]
    fn windows_come_apart_and_back_together() {
        let (grid, side, d) = (5, 3, 2);
        let x: Vec<f32> = (0..grid * grid * d).map(|value| value as f32).collect();
        let windows = partition(&x, grid, side, d);
        assert_eq!(windows.len(), 4 * side * side * d);
        // The second window starts at the fourth place of the first line,
        // and its third column is past the edge.
        assert_eq!(
            &windows[side * side * d..][..6],
            &[6.0, 7.0, 8.0, 9.0, 0.0, 0.0]
        );
        assert_eq!(unpartition(&windows, grid, side, d), x);
    }

    #[test]
    fn relative_tables_resize_linearly() {
        // Three distances of one float, resized to five.
        let table = [0.0f32, 1.0, 2.0];
        let resized = relative_table(&table, 1, 5);
        // PyTorch: F.interpolate(tensor([[[0., 1., 2.]]]), size=5, mode="linear").
        let expected = [0.0f32, 0.4, 1.0, 1.6, 2.0];
        for (got, want) in resized.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{resized:?}");
        }
        assert!(matches!(relative_table(&table, 1, 3), Cow::Borrowed(_)));
    }
}
