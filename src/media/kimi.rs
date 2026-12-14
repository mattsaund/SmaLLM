//! Kimi-VL's encoder of images (`kimivl`), MoonViT, as llama.cpp's `mtmd`
//! runs it.
//!
//! The image keeps its shape, resized with a bicubic filter so that its
//! sides are whole squares of 2 by 2 patches of 14 pixels and it has 8 to
//! 1,024 of them, and padded to keep its proportions. A convolution makes
//! each patch a row, and the learned positions, a table of 64 by 64, are
//! resized to the image and added. The blocks are a ViT with layer norms
//! and a GELU network, and queries and keys turn by the patch's column in
//! the first half of each head and by its line in the second, with the
//! numbers of a pair next to each other. Squares of 2 by 2 rows are put side
//! by side, each row of them normalized, and a GELU network makes the
//! language model's rows, between `<|media_start|>` and `<|media_end|>`.
//!
//! Kimi K2.5's (`kimik25`) is the same encoder with three changes, as
//! llama.cpp runs it. The image is shrunk only to fit its limits and padded
//! with black at the right and bottom to whole squares. The table of
//! positions is resized with ggml's bicubic filter. The network's GELU is
//! exact. Its rows go between `<|media_begin|>` and `<|media_end|>`.

use std::sync::Arc;

use super::pixtral::two_axis_angles;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches, read_row, resize_positions};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, Norm};

/// The base of the rotary angles.
const ROPE_BASE: f32 = 10_000.0;

/// Kimi-VL's encoder of images.
pub(crate) struct KimiVision {
    common: Common,
    patches: PatchEmbedding,
    /// The learned positions, `side` by `side`.
    positions: Vec<f32>,
    side: usize,
    vit: Vit,
    merge: usize,
    norm: Norm,
    up: Linear,
    down: Linear,
    min_pixels: usize,
    max_pixels: usize,
    /// Kimi K2.5's encoder rather than Kimi-VL's.
    k25: bool,
}

/// Kimi K2.5 keeps at most 512 patches a side.
const K25_SIDE: usize = 512;

impl KimiVision {
    pub fn bind(projector: &Projector) -> Result<KimiVision> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let activation = match () {
            _ if file.get_bool("clip.use_gelu") == Some(true) => Activation::Gelu,
            _ if file.get_bool("clip.use_silu") == Some(true) => Activation::Silu,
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
        let count = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side * side != count {
            return Err(Error::format("the positions are not a square"));
        }
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
        let mut positions = vec![0.0f32; count * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let merge = file
            .get_usize("clip.vision.projector.scale_factor")
            .unwrap_or(2);
        if !(1..=4).contains(&merge) {
            return Err(Error::format("the merge of patches is out of range"));
        }
        let merged = width * merge * merge;
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let hidden = rows("mm.1.weight")?;
        let output = rows("mm.2.weight")?;
        let area = common.patch_size * common.patch_size * merge * merge;
        let k25 = settings.projector == "kimik25";
        // Kimi K2.5's limits are in the file, or 2 to 4,096 merged squares.
        let (min_pixels, max_pixels) = match (
            k25,
            file.get_usize("clip.vision.image_min_pixels"),
            file.get_usize("clip.vision.image_max_pixels"),
        ) {
            (true, Some(least), Some(most)) if least > 0 && most > 0 => (least, most),
            (true, _, _) => (2 * area, 4096 * area),
            (false, _, _) => (8 * area, 1024 * area),
        };
        Ok(KimiVision {
            k25,
            norm: projector.norm("mm.input_norm", width)?,
            up: projector.linear("mm.1", hidden, merged)?,
            down: projector.linear("mm.2", output, hidden)?,
            min_pixels,
            max_pixels,
            common,
            patches,
            positions,
            side,
            vit,
            merge,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The image as the encoder reads it: Kimi-VL's resized to whole
    /// squares of merged patches and padded to keep its proportions, Kimi
    /// K2.5's shrunk to its limits and padded at the right and bottom.
    fn prepare(&self, image: &Image) -> Image {
        let patch = self.common.patch_size;
        let align = patch * self.merge;
        if !self.k25 {
            let (width, height) = resize::kept_shape(
                image.width(),
                image.height(),
                align,
                self.min_pixels,
                self.max_pixels,
                false,
            );
            return resize::fit_and_pad(image, width, height, Filter::Bicubic, [0, 0, 0]);
        }
        // In double precision, from whole patches, as llama.cpp computes it.
        let (width, height) = (image.width(), image.height());
        let limit = (self.max_pixels / (patch * patch)) as f64;
        let whole = |side: usize| ((side / patch) as f64).max(1.0);
        let longest = (K25_SIDE * patch) as f64;
        let scale = (limit / (whole(width) * whole(height)))
            .sqrt()
            .min(longest / width as f64)
            .min(longest / height as f64)
            .min(1.0);
        let fit = |side: usize| ((side as f64 * scale) as usize).clamp(1, K25_SIDE * patch);
        let (new_width, new_height) = (fit(width), fit(height));
        let content = match (new_width, new_height) == (width, height) {
            true => image.clone(),
            false => resize::resize(image, new_width, new_height, Filter::Bicubic),
        };
        let (canvas_width, canvas_height) = (
            new_width.next_multiple_of(align),
            new_height.next_multiple_of(align),
        );
        let mut canvas = Image::black(canvas_width, canvas_height);
        let pixels = canvas.pixels_mut();
        for (y, line) in content.pixels().chunks(new_width * 3).enumerate() {
            pixels[y * canvas_width * 3..][..new_width * 3].copy_from_slice(line);
        }
        canvas
    }

    /// The rows of an image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let resized = self.prepare(image);
        let (width, height) = (resized.width(), resized.height());
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        let positions = match self.k25 {
            true => bicubic_positions(&self.positions, self.side, d, across, down),
            false => resize_positions(&self.positions, self.side, d, across, down),
        };
        vit::add(&mut x, &positions);
        let rope = two_axis_angles(across, down, d / self.vit.heads, ROPE_BASE, true);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let mut merged = merge_patches(&x, d, across, down, self.merge);
        // Each patch's row of the squares normalized on its own.
        let input = merged.clone();
        vit::layer_norm_rows(projector, &input, &self.norm, 1e-5, &mut merged);
        let cols = d * self.merge * self.merge;
        let count = merged.len() / cols;
        let hidden = self.up.rows;
        let mut up = vec![0.0f32; count * hidden];
        vit::multiply(projector, &merged, cols, &mut [(&self.up, &mut up)]);
        let ones = vec![1.0f32; hidden];
        for row in up.chunks_mut(hidden) {
            match self.k25 {
                true => row
                    .iter_mut()
                    .for_each(|value| *value = super::whisper::gelu_exact(*value)),
                false => projector.kernels().gelu_mul(row, &ones),
            }
        }
        let mut rows = vec![0.0f32; count * self.down.rows];
        vit::multiply(projector, &up, hidden, &mut [(&self.down, &mut rows)]);
        let layout = Layout::Grid {
            width: across.div_ceil(self.merge),
            height: down.div_ceil(self.merge),
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}

/// The learned positions, a table of `side` by `side`, resized to `across`
/// by `down` as ggml's bicubic filter resizes: Keys' cubic (a = -0.75) on
/// the four nearest places of each axis, with the edges repeated and no
/// smoothing when it shrinks. Kimi K2.5 resizes its table so.
fn bicubic_positions(table: &[f32], side: usize, d: usize, across: usize, down: usize) -> Vec<f32> {
    if across == side && down == side {
        return table[..side * side * d].to_vec();
    }
    let a = -0.75f32;
    let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    // The four places and weights of each place of an axis of `count`.
    let taps = |count: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = count as f32 / side as f32;
        (0..count)
            .map(|i| {
                let x = (i as f32 + 0.5) / scale - 0.5;
                let first = x.floor();
                let dx = x - first;
                let at = |offset: i64| (first as i64 + offset).clamp(0, side as i64 - 1) as usize;
                let places = [at(-1), at(0), at(1), at(2)];
                (
                    places,
                    [far(dx + 1.0), near(dx), near(1.0 - dx), far(2.0 - dx)],
                )
            })
            .collect()
    };
    let (lines, columns) = (taps(down), taps(across));
    let mut out = vec![0.0f32; across * down * d];
    let mut inner = vec![0.0f32; d];
    for (index, row) in out.chunks_mut(d).enumerate() {
        let (line_places, line_weights) = lines[index / across];
        let (column_places, column_weights) = columns[index % across];
        // Down the lines first, then across, in ggml's order.
        for (column, column_weight) in column_places.iter().zip(column_weights) {
            inner.fill(0.0);
            for (line, line_weight) in line_places.iter().zip(line_weights) {
                let from = &table[(line * side + column) * d..][..d];
                for (sum, value) in inner.iter_mut().zip(from) {
                    *sum += line_weight * value;
                }
            }
            for (out, value) in row.iter_mut().zip(&inner) {
                *out += column_weight * value;
            }
        }
    }
    out
}
