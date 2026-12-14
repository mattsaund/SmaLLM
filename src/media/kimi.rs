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
//! Kimi K3.1's (`kimik31`) is Kimi K2.5's with RMS norms, heads wider than
//! the rows' width over their number, the table resized with ggml's plain
//! bilinear filter, and a projector of two maps with an exact GELU between
//! them and an RMS norm after, without biases. Its rows follow the text
//! `image WxH<|media_content|>` with the image's own size.
//!
//! Kimi K2.5's (`kimik25`) is the same encoder with three changes, as
//! llama.cpp runs it. The image is shrunk only to fit its limits and padded
//! with black at the right and bottom to whole squares. The table of
//! positions is resized with ggml's bicubic filter. The network's GELU is
//! exact. Its rows go between `<|media_begin|>` and `<|media_end|>`.

use std::sync::Arc;

use super::pixtral::two_axis_angles;
use super::resize::{self, Filter};
use super::vision::{
    Common, PatchEmbedding, bicubic_positions, bilinear_positions, media_id, merge_patches,
    read_row, resize_positions,
};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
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
    /// Kimi K2.5's encoder rather than Kimi-VL's, or Kimi K3.1's, whose
    /// projector has an RMS norm after it (`post_norm`) and none before.
    k25: bool,
    k31: bool,
    post_norm: Option<Vec<f32>>,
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
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            activation,
        )?;
        let k31 = settings.projector == "kimik31";
        vit.rms = k31;
        if vit.head_dim % 4 != 0 {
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
        // Kimi K3.1 reads images as Kimi K2.5 does.
        let k25 = settings.projector == "kimik25" || k31;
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
        let (norm, post_norm) = match k31 {
            true => (
                Norm {
                    gain: Vec::new(),
                    bias: Vec::new(),
                },
                Some(projector.vector("mm.post_norm.weight", output)?),
            ),
            false => (projector.norm("mm.input_norm", width)?, None),
        };
        Ok(KimiVision {
            k25,
            k31,
            post_norm,
            norm,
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

    /// The pieces of an image: its rows, after the text that gives its size
    /// for Kimi K3.1.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let mut pieces = Vec::with_capacity(2);
        if self.k31 {
            let size = format!(
                "image {}x{}<|media_content|>",
                image.width(),
                image.height()
            );
            pieces.push(Piece::Markup(size));
        }
        pieces.push(Piece::Media(self.rows(projector, image)?));
        Ok(pieces)
    }

    /// The rows of an image.
    fn rows(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let resized = self.prepare(image);
        let (width, height) = (resized.width(), resized.height());
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let (across, down) = (width / patch, height / patch);
        let positions = match (self.k31, self.k25) {
            (true, _) => bilinear_positions(&self.positions, self.side, d, across, down),
            (false, true) => bicubic_positions(&self.positions, self.side, d, across, down),
            (false, false) => resize_positions(&self.positions, self.side, d, across, down),
        };
        vit::add(&mut x, &positions);
        let rope = two_axis_angles(across, down, self.vit.head_dim, ROPE_BASE, true);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let mut merged = merge_patches(&x, d, across, down, self.merge);
        // Each patch's row of the squares normalized on its own, but for
        // Kimi K3.1's, which has its norm after the projector.
        if !self.k31 {
            let input = merged.clone();
            vit::layer_norm_rows(projector, &input, &self.norm, 1e-5, &mut merged);
        }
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
        if let Some(gains) = &self.post_norm {
            for row in rows.chunks_mut(gains.len()) {
                vit::rms_norm(row, gains, 1e-5);
            }
        }
        let layout = Layout::Grid {
            width: across.div_ceil(self.merge),
            height: down.div_ceil(self.merge),
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}
