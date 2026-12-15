//! The encoders of the Qwen VL models: Qwen2-VL, Qwen2.5-VL and Qwen3-VL,
//! and GLM-4V's and EXAONE 4.5's, built the same way.
//!
//! An image keeps its shape: it is resized to whole squares of two by two
//! patches, between a least and a most number of them (`smart_resize`).
//! The patches go through the blocks in squares of four, which the merger
//! at the end joins into one row each, and each patch turns its queries and
//! keys by its line and column (2D rope). What comes out is a grid of
//! rows, which the language model places by line and column too (M-RoPE).
//!
//! - **Qwen2.5-VL** attends within windows of 8 by 8 patches in most
//!   blocks, and every eighth block sees the whole image. Its blocks have
//!   RMS norms and gated SiLU networks.
//! - **Qwen3-VL** adds learned positions, resized to the image, and passes
//!   the rows of three blocks on to the language model beside the merger's
//!   (deepstack): each row of the image is four rows of the model's width
//!   side by side, which the first blocks of the model add in.
//! - **EXAONE 4.5** is Qwen2.5-VL's encoder with fewer heads of keys and
//!   values than of queries (8 of 32).
//! - **Ling 3 VL** (`ling3vl`) is Qwen3-VL's without the deepstack, with a
//!   layer norm of each patch (`mm.input_norm`) before the merger.
//! - **Youtu-VL** (`youtuvl`) puts SigLIP 2's blocks, with layer norms and
//!   GELU networks, in Qwen2.5-VL's windows of squares, with the blocks the
//!   file lists seeing the whole image. Its patches are a map of each
//!   patch's pixels, red, green and blue side by side, and its merger
//!   starts with an RMS norm. Its processor resizes the image as
//!   torchvision does, smoothing as it shrinks, to whole squares of two by
//!   two patches, and scales it down by fiftieths while it has more than
//!   36,864 patches. llama.cpp resizes without smoothing.
//! - **GLM-4V** (`glm4v`, GLM-4.1V to GLM-4.6V) pads the image to keep its
//!   shape, normalizes the patches with an RMS norm before its learned
//!   positions, which are resized with a bicubic filter, and has RMS norms
//!   and gated SiLU networks in its blocks. Its merger is a convolution of
//!   2 by 2 over each square, a map, a layer norm, an exact GELU and a
//!   gated SiLU network.
//! - **GLM-5.3-Flash** (`glm5v`) is GLM-4V's without the norm or the
//!   learned positions, with norms of the queries and keys, and its gated
//!   networks clamp what they read (its `swiglu_limit`). Its processor puts
//!   the image at the top left of a black canvas of whole squares, shrunk
//!   only to fit, with torchvision's bicubic filter, where llama.cpp has
//!   Pillow's.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, bicubic_positions, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::image::Image;
use crate::model::{Layout, Linear, Matrix, Media, Norm};
use crate::tensor::TensorType;

/// Patches merged into one row, per side.
const MERGE: usize = 2;

/// The rotary base of the encoder's 2D rope.
const ROPE_BASE: f32 = 10_000.0;

/// The rows of one block that Qwen3-VL passes to the language model.
struct Deepstack {
    block: usize,
    norm: Norm,
    fc1: Linear,
    fc2: Linear,
}

/// An encoder of the Qwen VL family.
pub(crate) struct Qwen {
    common: Common,
    vit: Vit,
    /// The patch convolution: the two of the file added, since an image is
    /// one frame read twice. Kept in memory of its own.
    patches: Linear,
    patch_map: Mapping,
    /// Learned positions on a square grid (Qwen3-VL).
    positions: Option<(Matrix, usize)>,
    /// Which blocks see the whole image. The others attend within windows
    /// (Qwen2.5-VL's every eighth, Youtu-VL's as its file lists them).
    whole: Vec<bool>,
    /// The side of a window, in merged rows.
    window: usize,
    deepstack: Vec<Deepstack>,
    merger: Merger,
    min_pixels: usize,
    max_pixels: usize,
    /// GLM-4V's encoder: the image padded to keep its shape, the patches
    /// normalized (`embed_norm`), and bicubic positions.
    glm: bool,
    /// GLM-5.3-Flash's canvas.
    glm5: bool,
    embed_norm: Option<Vec<f32>>,
    /// The norm of each patch's row before the merger (Ling 3 VL's, and
    /// Youtu-VL's RMS norm).
    merger_norm: Option<MergerNorm>,
    /// Youtu-VL's sizing and resize (see the module's notes).
    youtu: bool,
}

/// The norm of each row before the merger.
enum MergerNorm {
    /// A layer norm with the encoder's epsilon (Ling 3 VL).
    Layer(Norm),
    /// An RMS norm with gains alone (Youtu-VL).
    Rms(Vec<f32>),
}

/// The most patches Youtu-VL's processor lets an image have.
const YOUTU_MAX_PATCHES: usize = 36_864;

/// The epsilon of Youtu-VL's RMS norm before the merger.
const YOUTU_MERGER_EPS: f32 = 1e-6;

/// What joins each square of four rows into one of the language model's.
enum Merger {
    /// Qwen's: the four side by side, through two maps with GELU between.
    Mlp { up: Linear, down: Linear },
    /// GLM-4V's, boxed for its size.
    Glm(Box<GlmMerger>),
}

/// GLM-4V's merger: a convolution of 2 by 2 over each square, a map, a
/// layer norm, an exact GELU and a gated SiLU network.
struct GlmMerger {
    /// The convolution, its weights stored with a channel's four places
    /// side by side, as the file keeps them.
    conv: Linear,
    fc: Linear,
    norm: Norm,
    up: Linear,
    gate: Linear,
    down: Linear,
    /// GLM-5.3-Flash's limit on what the gated network reads.
    clamp: Option<f32>,
}

impl Merger {
    /// The width of the rows it makes.
    fn width(&self) -> usize {
        match self {
            Merger::Mlp { down, .. } => down.rows,
            Merger::Glm(glm) => glm.down.rows,
        }
    }
}

impl GlmMerger {
    fn bind(projector: &Projector, width: usize, clamp: Option<f32>) -> Result<GlmMerger> {
        let file = projector.gguf();
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let merged = rows("mm.model.fc.weight")?;
        let mut conv = vit::matrix_of(projector, "mm.patch_merger.weight", merged)?;
        if conv.matrix.cols != width * MERGE * MERGE {
            return Err(Error::format("GLM-4V's merger is not 2 by 2"));
        }
        conv.bias = Some(projector.vector("mm.patch_merger.bias", merged)?);
        let hidden = rows("mm.up.weight")?;
        let output = rows("mm.down.weight")?;
        Ok(GlmMerger {
            conv,
            fc: projector.linear("mm.model.fc", merged, merged)?,
            norm: projector.norm("mm.post_norm", merged)?,
            up: projector.linear("mm.up", hidden, merged)?,
            gate: projector.linear("mm.gate", hidden, merged)?,
            down: projector.linear("mm.down", output, hidden)?,
            clamp,
        })
    }

    /// The rows of the squares of `x`, four rows of `d` a square.
    fn run(&self, projector: &Projector, x: &[f32], d: usize) -> Vec<f32> {
        let group = MERGE * MERGE;
        let count = x.len() / (d * group);
        // Each square's channels with their four places side by side, as
        // the convolution's weights are stored.
        let mut squares = vec![0.0f32; x.len()];
        for (square, out) in x.chunks(d * group).zip(squares.chunks_mut(d * group)) {
            for (place, row) in square.chunks(d).enumerate() {
                for (channel, &value) in row.iter().enumerate() {
                    out[channel * group + place] = value;
                }
            }
        }
        let merged = self.conv.rows;
        let mut joined = vec![0.0f32; count * merged];
        vit::multiply(
            projector,
            &squares,
            d * group,
            &mut [(&self.conv, &mut joined)],
        );
        let mut mapped = vec![0.0f32; count * merged];
        vit::multiply(projector, &joined, merged, &mut [(&self.fc, &mut mapped)]);
        let mut normed = vec![0.0f32; mapped.len()];
        vit::layer_norm_rows(projector, &mapped, &self.norm, 1e-5, &mut normed);
        normed
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let hidden = self.up.rows;
        let (mut up, mut gate) = (vec![0.0f32; count * hidden], vec![0.0f32; count * hidden]);
        vit::multiply(
            projector,
            &normed,
            merged,
            &mut [(&self.up, &mut up), (&self.gate, &mut gate)],
        );
        let kernels = projector.kernels();
        for (gate, up) in gate.chunks_mut(hidden).zip(up.chunks(hidden)) {
            match self.clamp {
                Some(limit) => {
                    for (value, &up) in gate.iter_mut().zip(up.iter()) {
                        let gate = value.min(limit);
                        *value = gate / (1.0 + (-gate).exp()) * up.clamp(-limit, limit);
                    }
                }
                None => kernels.silu_mul(gate, up),
            }
        }
        let mut out = vec![0.0f32; count * self.down.rows];
        vit::multiply(projector, &gate, hidden, &mut [(&self.down, &mut out)]);
        out
    }
}

impl Qwen {
    pub fn bind(projector: &Projector) -> Result<Qwen> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let file = projector.gguf();
        let common = Common::read(projector)?;
        let (width, kind) = (settings.width, settings.projector.as_str());
        let activation = match () {
            _ if file.get_bool("clip.use_silu") == Some(true) => Activation::Silu,
            _ if file.get_bool("clip.use_gelu") == Some(true) => Activation::Gelu,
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
        // Qwen2.5-VL, and Qwen2.5-Omni's encoder of images, attend in
        // windows and normalize with RMS norms. The others see the whole
        // image and use LayerNorm.
        let windowed = matches!(kind, "qwen2.5vl_merger" | "qwen2.5o" | "exaone4_5");
        let glm = matches!(kind, "glm4v" | "glm5v");
        let glm5 = kind == "glm5v";
        vit.rms = windowed || glm;
        let clamp = file
            .get_f32("clip.vision.swiglu_clamp")
            .filter(|&limit| limit > 0.0);
        vit.swiglu_clamp = clamp;
        if vit.head_dim % 4 != 0 {
            return Err(Error::format("the encoder's heads do not split into four"));
        }
        let youtu = kind == "youtuvl";
        let (patches, patch_map) = patch_kernels(projector, width, common.patch_size, youtu)?;
        let positions = match file.tensor("v.position_embd.weight") {
            Some(tensor) => {
                let count = tensor.rows();
                let side = (count as f64).sqrt() as usize;
                if side * side != count {
                    return Err(Error::format("the learned positions are not a square"));
                }
                let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
                Some((matrix, side))
            }
            None => None,
        };
        let window_pattern = file.get_usize("clip.vision.n_wa_pattern").unwrap_or(0);
        if windowed && window_pattern == 0 {
            return Err(Error::format("Qwen2.5-VL's encoder has no window pattern"));
        }
        let blocks = vit.blocks.len();
        let whole: Vec<bool> = match file.get_array("clip.vision.wa_layer_indexes") {
            // The blocks listed see the whole image (Youtu-VL).
            Some(list) if youtu => {
                let listed: Vec<usize> = (0..list.len())
                    .filter_map(|i| list.number(i))
                    .map(|value| value as usize)
                    .collect();
                (0..blocks).map(|block| listed.contains(&block)).collect()
            }
            _ if youtu => {
                return Err(Error::format("Youtu-VL's encoder lists no whole blocks"));
            }
            _ => (0..blocks)
                .map(|block| window_pattern == 0 || (block + 1) % window_pattern == 0)
                .collect(),
        };
        let window_size = file.get_usize("clip.vision.window_size").unwrap_or(112);
        let window = (window_size / common.patch_size / MERGE).max(1);
        let mut deepstack = Vec::new();
        if let Some(flags) = file.get_array("clip.vision.is_deepstack_layers") {
            let merged = width * MERGE * MERGE;
            for block in (0..flags.len()).filter(|&i| flags.number(i).is_some_and(|v| v != 0.0)) {
                let name = |part: &str| format!("v.deepstack.{block}.{part}");
                deepstack.push(Deepstack {
                    block,
                    norm: projector.norm(&name("norm"), merged)?,
                    fc1: projector.linear(&name("fc1"), merged, merged)?,
                    fc2: projector.linear(&name("fc2"), settings.output, merged)?,
                });
            }
        }
        let merged = width * MERGE * MERGE;
        let merger = match glm {
            true => Merger::Glm(Box::new(GlmMerger::bind(projector, width, clamp)?)),
            false => {
                // As wide as the four rows it reads, but for Ling 3 VL's.
                let hidden = file
                    .tensor("mm.0.weight")
                    .map_or(merged, |tensor| tensor.rows());
                Merger::Mlp {
                    up: projector.linear("mm.0", hidden, merged)?,
                    down: projector.linear("mm.2", settings.output, hidden)?,
                }
            }
        };
        let embed_norm = match file.tensor("v.norm_embd.weight") {
            Some(_) if glm => Some(projector.vector("v.norm_embd.weight", width)?),
            _ => None,
        };
        // llama.cpp's limits: 8 to 4096 rows, unless the file says.
        // Youtu-VL's processor has its own (see `youtu_size`).
        let area = common.patch_size * common.patch_size * MERGE * MERGE;
        let min_pixels = file
            .get_usize("clip.vision.image_min_pixels")
            .unwrap_or(8 * area);
        let max_pixels = file
            .get_usize("clip.vision.image_max_pixels")
            .unwrap_or(4096 * area);
        Ok(Qwen {
            common,
            vit,
            patches,
            patch_map,
            positions,
            whole,
            window,
            deepstack,
            merger,
            min_pixels: min_pixels.max(area),
            max_pixels: max_pixels.max(area),
            glm,
            glm5,
            embed_norm,
            merger_norm: match kind {
                "ling3vl" => Some(MergerNorm::Layer(projector.norm("mm.input_norm", width)?)),
                "youtuvl" => Some(MergerNorm::Rms(
                    projector.vector("mm.input_norm.weight", width)?,
                )),
                _ => None,
            },
            youtu,
        })
    }

    /// The width of a row of what comes out: the model's, side by side with
    /// those of the deepstack blocks.
    pub fn output(&self) -> usize {
        self.merger.width() * (1 + self.deepstack.len())
    }

    /// The rows of an image: a grid of merged patches.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let factor = self.common.patch_size * MERGE;
        // Qwen's processor stretches the image to its size, rounding halves
        // to even. GLM-4V's keeps its shape and pads, rounding them away.
        let (width, height, resized) = match self.glm {
            true if self.glm5 => {
                let ((width, height), (inner_w, inner_h)) = glm5_canvas(
                    image.width(),
                    image.height(),
                    factor,
                    self.min_pixels,
                    self.max_pixels,
                );
                let inner = match (inner_w, inner_h) == (image.width(), image.height()) {
                    true => image.clone(),
                    false => resize::resize_torch(image, inner_w, inner_h, Filter::Bicubic),
                };
                (width, height, on_canvas(&inner, width, height))
            }
            false if self.youtu => {
                let (width, height) = youtu_size(
                    image.width(),
                    image.height(),
                    self.common.patch_size,
                    YOUTU_MAX_PATCHES,
                );
                let resized = resize::resize_torch(image, width, height, Filter::Bilinear);
                (width, height, resized)
            }
            false => {
                let (width, height) = smart_size(
                    image.width(),
                    image.height(),
                    factor,
                    self.min_pixels,
                    self.max_pixels,
                );
                let resized = resize::resize(image, width, height, Filter::Bicubic);
                (width, height, resized)
            }
            true => {
                let (width, height) = resize::kept_shape(
                    image.width(),
                    image.height(),
                    factor,
                    self.min_pixels,
                    self.max_pixels,
                    false,
                );
                let resized = resize::fit_and_pad(image, width, height, Filter::Bicubic, [0; 3]);
                (width, height, resized)
            }
        };
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let p = self.common.patch_size;
        let (across, down) = (width / p, height / p);
        let (blocks_x, blocks_y) = (across / MERGE, down / MERGE);
        // The patches in squares of two by two, as the merger joins them, and
        // the squares in windows where blocks attend within them.
        let windows = self.windows(blocks_x, blocks_y);
        let order: Vec<usize> = windows
            .iter()
            .flat_map(|w| w.blocks.iter().copied())
            .collect();
        let patches = square_order(&order, blocks_x);
        let d = self.vit.width;
        let mut x = self.embed(projector, &planes, width, height, &patches);
        if let Some(gains) = &self.embed_norm {
            for row in x.chunks_mut(d) {
                vit::rms_norm(row, gains, self.vit.eps);
            }
        }
        if let Some((matrix, side)) = &self.positions {
            let learned = match self.glm {
                true => {
                    let map = projector.gguf().mapping();
                    let mut table = vec![0.0f32; side * side * d];
                    for (index, row) in table.chunks_mut(d).enumerate() {
                        read_row(map, matrix, index, row);
                    }
                    bicubic_positions(&table, *side, d, across, down)
                }
                false => resized_positions(projector, matrix, *side, d, across, down),
            };
            for (row, &(px, py)) in x.chunks_mut(d).zip(&patches) {
                vit::add(
                    row,
                    &learned[(py * across + px) * d..(py * across + px + 1) * d],
                );
            }
        }
        let rope = rope_angles(&patches, self.vit.head_dim);
        // Rows of each window together, four to a merged row.
        let mut ranges = Vec::with_capacity(windows.len());
        let mut at = 0;
        for window in &windows {
            let rows = window.blocks.len() * MERGE * MERGE;
            ranges.push(at..at + rows);
            at += rows;
        }
        let taps: Vec<usize> = self.deepstack.iter().map(|stack| stack.block).collect();
        let pass = Pass {
            rope: Some(&rope),
            windows: Some((&ranges, &self.whole)),
            taps: &taps,
            rope_parts: 1,
            ..Pass::default()
        };
        let merged_rows = order.len();
        let mut deep: Vec<Vec<f32>> = Vec::new();
        self.vit.run(projector, &mut x, &pass, |block, rows| {
            let stack = self.deepstack.iter().find(|stack| stack.block == block);
            let stack = stack.expect("only the deepstack blocks are tapped");
            let mut normed = vec![0.0f32; rows.len()];
            vit::layer_norm_rows(projector, rows, &stack.norm, self.vit.eps, &mut normed);
            deep.push(self.merge(projector, &normed, &stack.fc1, &stack.fc2));
            Ok(())
        })?;
        match &self.merger_norm {
            Some(MergerNorm::Layer(norm)) => {
                let input = x.clone();
                vit::layer_norm_rows(projector, &input, norm, self.vit.eps, &mut x);
            }
            Some(MergerNorm::Rms(gains)) => {
                for row in x.chunks_mut(d) {
                    vit::rms_norm(row, gains, YOUTU_MERGER_EPS);
                }
            }
            None => {}
        }
        let main = match &self.merger {
            Merger::Mlp { up, down } => self.merge(projector, &x, up, down),
            Merger::Glm(glm) => glm.run(projector, &x, d),
        };
        // Back from the order of windows to that of the image, the model's
        // rows and the deepstack rows side by side.
        let out_width = self.merger.width();
        let total = self.output();
        let mut rows = vec![0.0f32; merged_rows * total];
        for (at, &block) in order.iter().enumerate() {
            let target = &mut rows[block * total..(block + 1) * total];
            target[..out_width].copy_from_slice(&main[at * out_width..(at + 1) * out_width]);
            for (index, stack) in deep.iter().enumerate() {
                let place = (index + 1) * out_width;
                target[place..place + out_width]
                    .copy_from_slice(&stack[at * out_width..(at + 1) * out_width]);
            }
        }
        let layout = Layout::Grid {
            width: blocks_x,
            height: blocks_y,
        };
        Ok(Arc::new(Media::new(
            rows,
            total,
            layout,
            media_id(projector, image),
        )?))
    }

    /// The merger: four rows side by side through two maps with GELU
    /// between them.
    fn merge(&self, projector: &Projector, x: &[f32], up: &Linear, down: &Linear) -> Vec<f32> {
        let merged = self.vit.width * MERGE * MERGE;
        let count = x.len() / merged;
        let mut middle = vec![0.0f32; count * up.rows];
        vit::multiply(projector, x, merged, &mut [(up, &mut middle)]);
        let ones = vec![1.0f32; up.rows];
        for row in middle.chunks_mut(up.rows) {
            projector.kernels().gelu_mul(row, &ones);
        }
        let mut out = vec![0.0f32; count * down.rows];
        vit::multiply(projector, &middle, up.rows, &mut [(down, &mut out)]);
        out
    }

    /// The rows of the patches, in the order of `patches`: the convolution
    /// of each, and its bias.
    fn embed(
        &self,
        projector: &Projector,
        planes: &[f32],
        width: usize,
        height: usize,
        patches: &[(usize, usize)],
    ) -> Vec<f32> {
        let p = self.common.patch_size;
        let cols = 3 * p * p;
        let mut inputs = vec![0.0f32; patches.len() * cols];
        for (input, &(px, py)) in inputs.chunks_mut(cols).zip(patches) {
            for channel in 0..3 {
                let plane = &planes[channel * width * height..];
                for ky in 0..p {
                    let row = (py * p + ky) * width + px * p;
                    let at = (channel * p + ky) * p;
                    input[at..at + p].copy_from_slice(&plane[row..row + p]);
                }
            }
        }
        let rows = self.patches.rows;
        let mut out = vec![0.0f32; patches.len() * rows];
        projector.multiply_in(
            &self.patch_map,
            &inputs,
            cols,
            &mut [(&self.patches, &mut out[..])],
        );
        out
    }

    /// The windows of merged rows that blocks attend within, in the order of
    /// the image: one for all when no block uses windows.
    fn windows(&self, across: usize, down: usize) -> Vec<Window> {
        if self.whole.iter().all(|&whole| whole) {
            let blocks = (0..across * down).collect();
            return vec![Window { blocks }];
        }
        let side = self.window;
        let mut windows = Vec::new();
        for y in (0..down).step_by(side) {
            for x in (0..across).step_by(side) {
                let mut blocks = Vec::new();
                for dy in 0..side.min(down - y) {
                    for dx in 0..side.min(across - x) {
                        blocks.push((y + dy) * across + x + dx);
                    }
                }
                windows.push(Window { blocks });
            }
        }
        windows
    }
}

/// A window of merged rows, by their places in the image.
struct Window {
    blocks: Vec<usize>,
}

/// The patches of the merged rows `order`, each as its four patches, the
/// first line of a square first: their columns and lines.
fn square_order(order: &[usize], blocks_x: usize) -> Vec<(usize, usize)> {
    let mut patches = Vec::with_capacity(order.len() * MERGE * MERGE);
    for &block in order {
        let (bx, by) = (block % blocks_x, block / blocks_x);
        for dy in 0..MERGE {
            for dx in 0..MERGE {
                patches.push((bx * MERGE + dx, by * MERGE + dy));
            }
        }
    }
    patches
}

/// The size Qwen's encoders resize an image to, with Python's rounding of
/// halves to even (see [`resize::kept_shape`]).
fn smart_size(
    width: usize,
    height: usize,
    factor: usize,
    min: usize,
    max: usize,
) -> (usize, usize) {
    resize::kept_shape(width, height, factor, min, max, true)
}

/// GLM-5.3-Flash's canvas of an image of `width` by `height`, as its
/// processor's `smart_resize` and `resize` make it: the image's sides
/// rounded up to whole multiples of `factor`, grown where that is fewer than
/// `min` pixels, and the tallest that fits where it is more than `max`; and
/// the size of the image on it, shrunk to fit and never grown but where it
/// has fewer than `min` pixels. The canvas first, then the image.
fn glm5_canvas(
    width: usize,
    height: usize,
    factor: usize,
    min: usize,
    max: usize,
) -> ((usize, usize), (usize, usize)) {
    let align = |value: usize| value.div_ceil(factor) * factor;
    let (mut canvas_h, mut canvas_w) = (align(height), align(width));
    if canvas_h * canvas_w < min {
        let scale = (min as f64 / (height as f64 * width as f64)).sqrt();
        canvas_h = align(((height as f64 * scale).ceil() as usize).max(1));
        canvas_w = align(((width as f64 * scale).ceil() as usize).max(1));
    }
    if canvas_h * canvas_w > max {
        // The tallest image whose canvas is within the most.
        let (mut low, mut high) = (1usize, height);
        let (mut best_h, mut best_w) = (factor, factor);
        while low <= high {
            let h = (low + high) / 2;
            let w = (width * h / height).max(1);
            let (aligned_h, aligned_w) = (align(h), align(w));
            if aligned_h * aligned_w <= max {
                (best_h, best_w) = (aligned_h, aligned_w);
                low = h + 1;
            } else {
                high = h - 1;
            }
        }
        (canvas_h, canvas_w) = (best_h, best_w);
    }
    let mut scale = (canvas_h as f64 / height as f64).min(canvas_w as f64 / width as f64);
    if height * width >= min {
        scale = scale.min(1.0);
    }
    let inner_h = ((height as f64 * scale).floor() as usize).clamp(1, canvas_h);
    let inner_w = ((width as f64 * scale).floor() as usize).clamp(1, canvas_w);
    ((canvas_w, canvas_h), (inner_w, inner_h))
}

/// `image` at the top left of a black canvas of `width` by `height`.
fn on_canvas(image: &Image, width: usize, height: usize) -> Image {
    if (image.width(), image.height()) == (width, height) {
        return image.clone();
    }
    let mut pixels = vec![0u8; width * height * 3];
    for (line, row) in image.pixels().chunks(image.width() * 3).enumerate() {
        pixels[line * width * 3..][..row.len()].copy_from_slice(row);
    }
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// The size Youtu-VL's processor resizes an image to: each side scaled
/// and rounded up to whole squares of two by two patches, the scale
/// lowered by fiftieths, in double precision as Python does it, while the
/// image would have more than `max_patches` patches.
fn youtu_size(width: usize, height: usize, patch: usize, max_patches: usize) -> (usize, usize) {
    let square = (patch * MERGE) as f64;
    let side = |scale: f64, size: usize| -> usize {
        let scaled = ((size as f64 * scale) / square).ceil() * square;
        scaled.max(square) as usize
    };
    let mut scale = 1.0f64;
    loop {
        let (w, h) = (side(scale, width), side(scale, height));
        let patches = (h as f64 / patch as f64) * (w as f64 / patch as f64);
        if patches <= max_patches as f64 || scale <= 0.0 {
            return (w, h);
        }
        scale -= 0.02;
    }
}

/// The angles of each patch's 2D rope: for a head of `head_dim`, half its
/// pairs turn by the patch's line and half by its column, each half with
/// frequencies from the top, as ggml's vision rope computes them in single
/// precision.
pub(crate) fn rope_angles(patches: &[(usize, usize)], head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 2;
    let scale = ROPE_BASE.powf(-2.0 / pairs as f32);
    let mut out = Vec::with_capacity(patches.len() * head_dim);
    for &(x, y) in patches {
        let (mut by_line, mut by_column) = (y as f32, x as f32);
        for pair in 0..pairs {
            let theta = match pair < pairs / 2 {
                true => by_line,
                false => by_column,
            };
            out.push(theta.cos());
            out.push(theta.sin());
            match pair < pairs / 2 {
                true => by_line *= scale,
                false => by_column *= scale,
            }
        }
    }
    out
}

/// Learned positions on a grid of `side` by `side`, resized to `across` by
/// `down` patches as ggml's bilinear interpolation with aligned corners
/// does it: rows of `width` floats, line after line.
fn resized_positions(
    projector: &Projector,
    matrix: &Matrix,
    side: usize,
    width: usize,
    across: usize,
    down: usize,
) -> Vec<f32> {
    let map = projector.gguf().mapping();
    let row = |at: usize| {
        let mut out = vec![0.0f32; width];
        let start = matrix.offset + at * matrix.row_bytes;
        let bytes = &map.as_slice()[start..start + matrix.row_bytes];
        crate::tensor::quant::dequantize_row(matrix.ty, bytes, &mut out);
        out
    };
    let table: Vec<Vec<f32>> = (0..side * side).map(row).collect();
    let factor = |out: usize| match out > 1 && side > 1 {
        true => (out - 1) as f32 / (side - 1) as f32,
        false => out as f32 / side as f32,
    };
    let (fx, fy) = (factor(across), factor(down));
    let mut out = vec![0.0f32; across * down * width];
    for oy in 0..down {
        let y = oy as f32 / fy;
        let y0 = (y.floor() as usize).min(side - 1);
        let y1 = (y0 + 1).min(side - 1);
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        for ox in 0..across {
            let x = ox as f32 / fx;
            let x0 = (x.floor() as usize).min(side - 1);
            let x1 = (x0 + 1).min(side - 1);
            let dx = (x - x0 as f32).clamp(0.0, 1.0);
            let (a, b) = (&table[y0 * side + x0], &table[y0 * side + x1]);
            let (c, d) = (&table[y1 * side + x0], &table[y1 * side + x1]);
            let target = &mut out[(oy * across + ox) * width..(oy * across + ox + 1) * width];
            for i in 0..width {
                target[i] = a[i] * (1.0 - dx) * (1.0 - dy)
                    + b[i] * dx * (1.0 - dy)
                    + c[i] * (1.0 - dx) * dy
                    + d[i] * dx * dy;
            }
        }
    }
    out
}

/// The patch convolution of Qwen's encoders: two kernels, for two frames of
/// a video, which an image reads both of. Added into one, in floats.
fn patch_kernels(
    projector: &Projector,
    width: usize,
    patch: usize,
    pixels_first: bool,
) -> Result<(Linear, Mapping)> {
    let first = vit::matrix_of(projector, "v.patch_embd.weight", width)?;
    let cols = 3 * patch * patch;
    if first.matrix.cols != cols {
        return Err(Error::format("the patch convolution has another size"));
    }
    let second = match projector.gguf().tensor("v.patch_embd.weight.1") {
        Some(_) => Some(vit::matrix_of(projector, "v.patch_embd.weight.1", width)?),
        None => None,
    };
    let map = projector.gguf().mapping();
    let read = |linear: &Linear, row: usize, out: &mut [f32]| {
        let matrix = &linear.matrix;
        let start = matrix.offset + row * matrix.row_bytes;
        let bytes = &map.as_slice()[start..start + matrix.row_bytes];
        crate::tensor::quant::dequantize_row(matrix.ty, bytes, out);
    };
    let mut values = vec![0.0f32; width * cols];
    let mut other = vec![0.0f32; cols];
    for (row, out) in values.chunks_mut(cols).enumerate() {
        read(&first, row, out);
        if let Some(second) = &second {
            read(second, row, &mut other);
            vit::add(out, &other);
        }
        if pixels_first {
            // A map of each pixel's three channels side by side, line by
            // line (SigLIP 2's patches), into the convolution's order of a
            // plane of each channel.
            other.copy_from_slice(out);
            for channel in 0..3 {
                for pixel in 0..patch * patch {
                    out[channel * patch * patch + pixel] = other[pixel * 3 + channel];
                }
            }
        }
    }
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias = match projector.gguf().tensor("v.patch_embd.bias") {
        Some(_) => Some(projector.vector("v.patch_embd.bias", width)?),
        None => None,
    };
    let linear = Linear {
        matrix: Matrix {
            ty: TensorType::F32,
            rows: width,
            cols,
            offset: 0,
            row_bytes: cols * 4,
        },
        first_row: 0,
        rows: width,
        bias,
    };
    Ok((linear, Mapping::from_vec(bytes)))
}

/// The ranges of rows of windows, for tests.
#[cfg(test)]
fn window_ranges(windows: &[Window]) -> Vec<std::ops::Range<usize>> {
    let mut at = 0;
    windows
        .iter()
        .map(|window| {
            let rows = window.blocks.len() * MERGE * MERGE;
            at += rows;
            at - rows..at
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_sized_as_llama_cpp_sizes_them() {
        // 640 by 488 with squares of 32: 488 / 32 = 15.25 rounds to 15.
        assert_eq!(smart_size(640, 488, 32, 8 * 1024, 4096 * 1024), (640, 480));
        // Too many pixels: scaled down to fit.
        let (w, h) = smart_size(4000, 3000, 28, 8 * 784, 4096 * 784);
        assert!(w * h <= 4096 * 784 && w % 28 == 0 && h % 28 == 0);
        // Too few: scaled up.
        let (w, h) = smart_size(20, 20, 32, 8 * 1024, 4096 * 1024);
        assert!(w * h >= 8 * 1024);
        // A half rounds to even, as Python's round does: 48 / 32 = 1.5.
        assert_eq!(smart_size(48, 80, 32, 0, usize::MAX).0, 64);
        assert_eq!(smart_size(80, 80, 32, 0, usize::MAX).0, 64);
    }

    #[test]
    fn glm5_puts_images_on_a_canvas_as_its_processor_does() {
        // A photo fits: its sides rounded up to whole squares of 28, the
        // image as it is at the top left.
        assert_eq!(
            glm5_canvas(640, 488, 28, 12_544, 6_272_000),
            ((644, 504), (640, 488))
        );
        // A small image grows to 16 squares at least.
        let ((w, h), (iw, ih)) = glm5_canvas(50, 50, 28, 12_544, 6_272_000);
        assert!(w * h >= 12_544 && iw <= w && ih <= h, "{w} {h} {iw} {ih}");
        // A large one shrinks to the tallest canvas within the most.
        let ((w, h), (iw, ih)) = glm5_canvas(8000, 6000, 28, 12_544, 6_272_000);
        assert!(w * h <= 6_272_000 && w % 28 == 0 && h % 28 == 0, "{w} {h}");
        assert!(
            iw <= w && ih <= h && iw * 6000 / 8000 <= ih + 1,
            "{iw} {ih}"
        );
    }

    #[test]
    fn youtu_vl_sizes_images_as_its_processor_does() {
        // What `get_image_size_for_patches` of Youtu-VL's processor gives,
        // with patches of 16 and at most 36,864 of them.
        for ((width, height), expected) in [
            ((640, 488), (640, 512)),
            ((654, 150), (672, 160)),
            ((1100, 900), (1120, 928)),
            ((4000, 3000), (3520, 2656)),
            ((8000, 6000), (3520, 2656)),
            ((10, 10), (32, 32)),
            ((6000, 100), (6016, 128)),
        ] {
            assert_eq!(youtu_size(width, height, 16, YOUTU_MAX_PATCHES), expected);
        }
    }

    #[test]
    fn patches_go_in_squares_and_windows() {
        let order = [0, 1, 2, 3];
        let patches = square_order(&order, 2);
        assert_eq!(patches[..4], [(0, 0), (1, 0), (0, 1), (1, 1)]);
        assert_eq!(patches[4..8], [(2, 0), (3, 0), (2, 1), (3, 1)]);
        let angles = rope_angles(&[(3, 5)], 8);
        // The first pair turns by the line, the third by the column.
        assert!((angles[0] - 5f32.cos()).abs() < 1e-6);
        assert!((angles[4] - 3f32.cos()).abs() < 1e-6);
        let windows = vec![Window { blocks: vec![0, 1] }, Window { blocks: vec![2] }];
        assert_eq!(window_ranges(&windows), [0..8, 8..12]);
    }
}
